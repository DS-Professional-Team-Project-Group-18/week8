"""Tests for the fixes made after the internal code review (Tahsan, 2 December 2026).

Each test matches one finding in the review: data loading, quality checks,
snapshot folders, gap filling, input checks, configuration and safe model files.
"""

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config
from src.data import download_data, quality
from src.data.load import (
    latest_snapshot,
    load_constraint_breakdown,
    load_day_ahead,
    load_generation_mix,
    parse_dates,
)
from src.evaluation.metrics import skill_score
from src.features.build_features import aggregate_generation_daily, fill_short_gaps, split_by_date
from src.models.baselines import moving_average, seasonal_naive
from src.models.lstm import LSTMConfig, Scaler


def write_d1(folder, name, dates, volumes):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Date": dates, "Thermal Volume": volumes, "Thermal Cost": [1] * len(dates)}).to_csv(
        folder / name, index=False
    )


# ---------- dates are parsed per file with one explicit format ----------
def test_uk_dates_in_one_file_are_read_day_first_even_if_other_files_are_iso(tmp_path):
    iso_days = [f"2017-04-{d:02d}" for d in range(1, 21)]
    write_d1(tmp_path, "constraint-breakdown-2017-2018.csv", iso_days, [1] * 20)
    write_d1(tmp_path, "constraint-breakdown-2018-2019.csv", ["01/04/2018", "02/04/2018"], [5, 6])
    d1 = load_constraint_breakdown(tmp_path)
    assert pd.Timestamp("2018-04-01") in set(d1["date"])  # 1 April, not 4 January
    assert pd.Timestamp("2018-01-04") not in set(d1["date"])


def test_mixed_date_formats_in_one_file_raise():
    with pytest.raises(ValueError, match="Dates must all be"):
        parse_dates(pd.Series(["2018-04-01", "02/04/2018"]))


def test_dates_with_a_time_part_are_parsed():
    out = parse_dates(pd.Series(["2018-04-01 00:00:00", "2018-04-02T00:00:00"]))
    assert list(out) == [pd.Timestamp("2018-04-01"), pd.Timestamp("2018-04-02")]


# ---------- unexpected input data ----------
def test_volumes_with_thousands_separators_are_read_as_numbers(tmp_path):
    (tmp_path / "constraint-breakdown-2018-2019.csv").write_text(
        'Date,Thermal Volume,Thermal Cost\n2018-04-01,"-1,234","5,000"\n'
    )
    d1 = load_constraint_breakdown(tmp_path)
    assert d1["thermal_volume_signed"].item() == -1234
    assert d1["thermal_cost"].item() == 5000


def test_only_empty_constraint_files_raise_a_clear_error(tmp_path):
    (tmp_path / "constraint-breakdown-2018-2019.csv").write_text("Date,Thermal Volume,Thermal Cost\n")
    with pytest.raises(ValueError, match="empty"):
        load_constraint_breakdown(tmp_path)


def test_every_generation_file_is_read(tmp_path):
    for i, t in enumerate(["2024-01-01T00:00:00Z", "2024-01-01T00:30:00Z"]):
        pd.DataFrame({"DATETIME": [t], "WIND": [100], "GENERATION": [1000]}).to_csv(
            tmp_path / f"df_fuel_ckan_{i}.csv", index=False
        )
    assert len(load_generation_mix(tmp_path)) == 2


# ---------- duplicates and the clock change ----------
def write_d3(folder, rows):
    pd.DataFrame(rows, columns=["Constraint Group", "Date (GMT/BST)", "Limit (MW)", "Flow (MW)"]).to_csv(
        folder / "day-ahead-constraint.csv", index=False
    )


def test_exact_copies_are_removed_but_both_clock_change_readings_are_kept(tmp_path):
    write_d3(
        tmp_path,
        [
            ["B6", "2025-03-01T10:00:00", 1000, 500],
            ["B6", "2025-03-01T10:00:00", 1000, 500],  # exact copy -> removed
            ["B6", "2025-10-26T01:00:00", 1000, 300],  # clocks go back: 01:00 happens twice
            ["B6", "2025-10-26T01:00:00", 1000, 350],
        ],
    )
    d3 = load_day_ahead(tmp_path)
    assert d3.attrs["raw_duplicates"] == 1
    assert len(d3) == 3
    report = pd.DataFrame(quality.check_day_ahead(d3))
    assert report.loc[report["check"].str.startswith("duplicate rows"), "status"].item() == quality.WARN
    assert report.loc[report["check"].str.startswith("unique"), "status"].item() == quality.PASS


def test_a_repeated_timestamp_on_a_normal_day_is_a_fail(tmp_path):
    write_d3(tmp_path, [["B6", "2025-03-01T10:00:00", 1000, 500], ["B6", "2025-03-01T10:00:00", 1000, 650]])
    report = pd.DataFrame(quality.check_day_ahead(load_day_ahead(tmp_path)))
    assert report.loc[report["check"].str.startswith("unique"), "status"].item() == quality.FAIL


def test_quality_report_shows_duplicates_found_in_the_raw_files(tmp_path):
    write_d1(tmp_path, "constraint-breakdown-2017-2018.csv", ["2018-03-31"], [-5])
    write_d1(tmp_path, "constraint-breakdown-2018-2019.csv", ["2018-03-31", "2018-04-01"], [-7, 3])
    report = pd.DataFrame(quality.check_constraint_breakdown(load_constraint_breakdown(tmp_path)))
    row = report[report["check"] == "duplicate dates in raw files"]
    assert row["status"].item() == quality.WARN
    assert row["detail"].item().startswith("1 duplicate")


# ---------- a FAIL stops the pipeline; empty data gives a clear message ----------
def test_a_fail_stops_the_pipeline():
    report = pd.DataFrame([{"dataset": "D1", "check": "x", "status": quality.FAIL, "detail": "broken"}])
    with pytest.raises(quality.DataQualityError, match="broken"):
        quality.raise_on_fail(report)


def test_no_fail_lets_the_pipeline_continue():
    report = pd.DataFrame([{"dataset": "D1", "check": "x", "status": quality.WARN, "detail": "ok"}])
    quality.raise_on_fail(report)  # no error


def test_empty_data_gives_a_clear_error():
    with pytest.raises(ValueError, match="D1 constraint breakdown is empty"):
        quality.check_constraint_breakdown(pd.DataFrame(columns=["date", "thermal_volume_signed"]))


# ---------- snapshot folders ----------
def test_empty_or_incomplete_snapshot_is_never_used(tmp_path):
    good = tmp_path / "snapshot_20261101"
    for name in ["constraint_breakdown", "generation_mix"]:
        (good / name).mkdir(parents=True)
        (good / name / "a.csv").write_text("x\n1\n")
    (tmp_path / "snapshot_20261203" / "constraint_breakdown").mkdir(parents=True)  # failed download
    assert latest_snapshot(tmp_path) == good


def test_pinned_snapshot_is_used_and_a_missing_pin_raises(tmp_path):
    for snap in ["snapshot_20261101", "snapshot_20261203"]:
        for name in ["constraint_breakdown", "generation_mix"]:
            (tmp_path / snap / name).mkdir(parents=True)
            (tmp_path / snap / name / "a.csv").write_text("x\n1\n")
    assert latest_snapshot(tmp_path, "20261101").name == "snapshot_20261101"
    assert latest_snapshot(tmp_path, "latest").name == "snapshot_20261203"
    with pytest.raises(FileNotFoundError):
        latest_snapshot(tmp_path, "20250101")


def fake_config(tmp_path):
    cfg = load_config()
    cfg["paths"] = dict(cfg["paths"], raw=str(tmp_path / "raw"))
    return cfg


def test_failed_download_leaves_no_snapshot_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(download_data, "load_config", lambda: fake_config(tmp_path))

    def no_internet(*args, **kwargs):
        raise RuntimeError("no internet")

    monkeypatch.setattr(download_data, "list_csv_resources", no_internet)
    with pytest.raises(RuntimeError):
        download_data.download_all()
    assert list((tmp_path / "raw").iterdir()) == []


def test_unknown_dataset_name_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(download_data, "load_config", lambda: fake_config(tmp_path))
    with pytest.raises(ValueError, match="Unknown dataset"):
        download_data.download_all(only="constraint_breakdwn")


def test_second_download_on_the_same_day_never_overwrites_the_first(tmp_path):
    now = pd.Timestamp("2026-12-03 15:30:00").to_pydatetime()
    (tmp_path / "snapshot_20261203").mkdir()
    tmp = tmp_path / ".downloading"
    tmp.mkdir()
    final = download_data.finish_snapshot(tmp, tmp_path, now)
    assert final.name == "snapshot_20261203_153000"


# ---------- gap filling and zero generation ----------
def test_only_short_gaps_are_filled():
    s = pd.DataFrame({"x": [1.0, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, np.nan, 10.0]})
    out = fill_short_gaps(s, max_gap=2)
    assert out["x"].iloc[1:3].tolist() == [2.0, 3.0]  # gap of 2: filled
    assert out["x"].iloc[4:9].isna().all()  # gap of 5: left missing, not half-filled


def test_zero_generation_gives_missing_wind_share_not_infinity():
    t = pd.date_range("2024-01-10", periods=48, freq="30min", tz="UTC")
    gen = np.full(48, 1000.0)
    gen[5] = 0
    d2 = pd.DataFrame({"DATETIME": t, "WIND": 100.0, "GENERATION": gen})
    daily = aggregate_generation_daily(d2)
    assert np.isfinite(daily["wind_share_pct"]).all()


# ---------- clear errors instead of crashes or silent NaN ----------
def test_skill_score_with_a_perfect_baseline_raises():
    with pytest.raises(ValueError, match="undefined"):
        skill_score([1, 2, 3], [1, 2, 4], [1, 2, 3])


@pytest.mark.parametrize("fn, kwargs", [(moving_average, {"window": 0}), (seasonal_naive, {"season": 0})])
def test_baselines_reject_a_zero_window(fn, kwargs):
    with pytest.raises(ValueError):
        fn(pd.Series([1.0, 2.0, 3.0]), **kwargs)


def test_scaler_needs_two_rows():
    with pytest.raises(ValueError, match="at least 2"):
        Scaler.fit(pd.DataFrame({"a": [1.0]}))


def test_split_dates_outside_the_data_raise():
    table = pd.DataFrame({"target": 1.0}, index=pd.date_range("2020-01-01", "2024-12-31", freq="D"))
    split = {
        "train_end": "2023-03-31",
        "val_start": "2023-04-02",
        "val_end": "2024-03-31",
        "test_start": "2025-04-02",
        "test_end": "2026-03-31",
    }
    with pytest.raises(ValueError, match="No data"):
        split_by_date(table, split)


# ---------- configuration and safe model files ----------
def test_lstm_seed_comes_from_config():
    assert LSTMConfig().seed == load_config()["seed"]


def test_saved_lstm_file_loads_safely(tmp_path):
    model = torch.nn.Linear(2, 1)
    torch.save(
        {"state_dict": model.state_dict(), "config": {"window": 28}, "scaler_mean": {"a": 1.0}, "y_mean": 0.5},
        tmp_path / "m.pt",
    )
    saved = torch.load(tmp_path / "m.pt", weights_only=True)  # refuses anything that could run code
    assert saved["config"]["window"] == 28
