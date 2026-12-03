"""Integration test of the whole pipeline, and tests for downloading and importing NESO files.

No internet is used: the NESO website is replaced by small fake answers, and the
pipeline runs on a small made-up snapshot in a temporary folder.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import run_pipeline
from src.config import load_config
from src.data import download_data, import_downloads, quality
from src.evaluation.metrics import diebold_mariano, mae, mase

SPLIT = {
    "train_end": "2024-03-31",
    "val_start": "2024-04-02",
    "val_end": "2025-03-31",
    "test_start": "2025-04-02",
    "test_end": "2026-03-31",
}


def config_in(tmp_path):
    """Project settings with every folder inside ``tmp_path``."""
    cfg = load_config()
    cfg["paths"] = {k: str(tmp_path / v) for k, v in cfg["paths"].items()}
    cfg["split"] = SPLIT
    return cfg


def make_snapshot(raw):
    """A small but complete snapshot: daily D1 for 2023-26 and half-hourly D2 for the same days."""
    snap = raw / "snapshot_20260401"
    (snap / "constraint_breakdown").mkdir(parents=True)
    (snap / "generation_mix").mkdir(parents=True)
    rng = np.random.default_rng(0)
    days = pd.date_range("2023-01-01", "2026-03-31", freq="D")
    pd.DataFrame(
        {"Date": days.strftime("%Y-%m-%d"), "Thermal Volume": -rng.integers(0, 50_000, len(days)), "Thermal Cost": 1}
    ).to_csv(snap / "constraint_breakdown" / "constraint-breakdown.csv", index=False)
    times = pd.date_range("2022-12-31", "2026-04-01", freq="30min", tz="UTC")
    pd.DataFrame(
        {
            "DATETIME": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "WIND": rng.uniform(1000, 15000, len(times)).round(),
            "GENERATION": rng.uniform(20000, 40000, len(times)).round(),
        }
    ).to_csv(snap / "generation_mix" / "df_fuel_ckan.csv", index=False)
    return snap


# ---------- integration: the whole pipeline end to end ----------
def test_pipeline_runs_end_to_end_and_saves_every_output(tmp_path, monkeypatch):
    cfg = config_in(tmp_path)
    make_snapshot(Path(cfg["paths"]["raw"]))
    monkeypatch.setattr(run_pipeline, "load_config", lambda: cfg)
    run_pipeline.main()
    results = Path(cfg["paths"]["results"])
    table = pd.read_parquet(Path(cfg["paths"]["processed"]) / "daily_model_table_20260401.parquet")
    assert len(table) == len(pd.date_range("2023-01-01", "2026-03-31"))
    assert (results / "dq_report.csv").exists() and (results / "eda_by_financial_year.csv").exists()
    scores = pd.read_csv(results / "baseline_metrics.csv")
    assert set(scores["split"]) == {"val", "test"}
    assert set(scores["model"]) == {"persistence", "seasonal_naive_7d", "moving_average_7d"}


def test_pipeline_stops_when_a_quality_check_fails(tmp_path, monkeypatch):
    cfg = config_in(tmp_path)
    snap = make_snapshot(Path(cfg["paths"]["raw"]))
    d1 = pd.read_csv(snap / "constraint_breakdown" / "constraint-breakdown.csv")
    d1.iloc[::20].to_csv(snap / "constraint_breakdown" / "constraint-breakdown.csv", index=False)  # 95% of days missing
    monkeypatch.setattr(run_pipeline, "load_config", lambda: cfg)
    with pytest.raises(quality.DataQualityError):
        run_pipeline.main()
    assert (Path(cfg["paths"]["results"]) / "dq_report.csv").exists()  # report saved first


def test_financial_year_label():
    assert run_pipeline.financial_year(pd.Timestamp("2025-03-31")) == "2024-25"
    assert run_pipeline.financial_year(pd.Timestamp("2025-04-01")) == "2025-26"


# ---------- generation-mix quality checks ----------
def test_generation_checks_flag_gaps_negatives_and_zero_generation():
    t = pd.date_range("2024-01-01", periods=6, freq="30min", tz="UTC").delete(2)
    d2 = pd.DataFrame({"DATETIME": t, "WIND": [1, -1, 3, 4, 5], "GENERATION": [10, 10, 0, 10, 10]})
    report = pd.DataFrame(quality.check_generation_mix(d2)).set_index("check")["status"]
    assert report["no missing half-hours"] == quality.WARN
    assert report["no negative generation"] == quality.WARN
    assert report["no zero total generation"] == quality.WARN
    assert report["missing WIND"] == quality.PASS


# ---------- downloading (the NESO website is faked) ----------
class FakeResponse:
    def __init__(self, body=None, chunks=()):
        self.body, self.chunks = body, chunks

    def raise_for_status(self):
        pass

    def json(self):
        return self.body

    def iter_content(self, size):
        return iter(self.chunks)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_csv_resources_are_listed_and_errors_are_clear(monkeypatch):
    body = {
        "success": True,
        "result": {
            "resources": [
                {"name": "a", "url": "https://x/a.csv", "format": "CSV"},
                {"name": "b", "url": "https://x/b.pdf", "format": "PDF"},
            ]
        },
    }
    monkeypatch.setattr(download_data.requests, "get", lambda *a, **k: FakeResponse(body))
    assert download_data.list_csv_resources("api", "id") == [{"name": "a", "url": "https://x/a.csv"}]
    monkeypatch.setattr(download_data.requests, "get", lambda *a, **k: FakeResponse({"success": False}))
    with pytest.raises(RuntimeError, match="error"):
        download_data.list_csv_resources("api", "id")
    no_csv = {"success": True, "result": {"resources": [{"url": "https://x/b.pdf", "format": "PDF"}]}}
    monkeypatch.setattr(download_data.requests, "get", lambda *a, **k: FakeResponse(no_csv))
    with pytest.raises(RuntimeError, match="No CSV"):
        download_data.list_csv_resources("api", "id")


def test_successful_download_creates_one_complete_snapshot_with_metadata(tmp_path, monkeypatch):
    cfg = config_in(tmp_path)
    monkeypatch.setattr(download_data, "load_config", lambda: cfg)
    monkeypatch.setattr(
        download_data, "list_csv_resources", lambda api, pid: [{"name": "f", "url": f"https://x/{pid}.csv"}]
    )
    monkeypatch.setattr(download_data.requests, "get", lambda *a, **k: FakeResponse(chunks=[b"a,b\n", b"1,2\n"]))
    snap = download_data.download_all()
    assert snap.name.startswith("snapshot_")
    meta = json.loads((snap / "generation_mix" / "metadata.json").read_text())
    assert meta["files"][0]["rows"] == 1 and len(meta["files"][0]["sha256"]) == 64
    assert not any(p.name.startswith(".downloading") for p in snap.parent.iterdir())


# ---------- importing files downloaded in a browser ----------
def test_browser_files_are_imported_into_a_snapshot(tmp_path, monkeypatch):
    cfg = config_in(tmp_path)
    monkeypatch.setattr(import_downloads, "load_config", lambda: cfg)
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    (incoming / "constraint-breakdown-2024-2025.csv").write_text("Date,Thermal Volume\n2024-04-01,5\n")
    (incoming / "df_fuel_ckan.csv").write_text("DATETIME,WIND\n2024-04-01T00:00:00Z,1\n")
    snap = import_downloads.import_folder(incoming)
    assert (snap / "constraint_breakdown" / "constraint-breakdown-2024-2025.csv").exists()
    meta = json.loads((snap / "generation_mix" / "metadata.json").read_text())
    assert meta["files"][0]["rows"] == 1


def test_import_with_no_neso_files_raises_and_leaves_no_snapshot(tmp_path, monkeypatch):
    cfg = config_in(tmp_path)
    monkeypatch.setattr(import_downloads, "load_config", lambda: cfg)
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        import_downloads.import_folder(tmp_path / "empty")
    raw = Path(cfg["paths"]["raw"])
    assert list(raw.iterdir()) == []


# ---------- remaining metric errors ----------
def test_metric_input_errors_are_clear():
    with pytest.raises(ValueError, match="No overlapping"):
        mae([np.nan, 1.0], [1.0, np.nan])
    with pytest.raises(ValueError, match="too short"):
        mase([1, 2], [1, 2], [5])
    with pytest.raises(ValueError, match="constant"):
        mase([1, 2], [1, 2], [5, 5, 5])
    with pytest.raises(ValueError, match="Length mismatch"):
        diebold_mariano([1, 2, 3], [1, 2, 3], [1, 2])
    with pytest.raises(ValueError, match="Too few"):
        diebold_mariano([1, 2], [1, 2], [2, 3])
