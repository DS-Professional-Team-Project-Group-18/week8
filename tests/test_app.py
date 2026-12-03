"""Tests for the Streamlit app (app.py): normal inputs, missing data and invalid inputs.

The app is copied into a temporary folder with small made-up data, so these
tests do not need the real NESO files. Chronos is replaced by a tiny fake that
returns "yesterday's value" with a band of +/-50%, so no model is downloaded.
"""

import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
torch = pytest.importorskip("torch")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app.py"
MISSING_DAY = pd.Timestamp("2025-04-08")


class FakeChronos:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def predict_quantiles(self, context, prediction_length, quantile_levels):
        last = float(context[-1])
        return torch.tensor([[[0.5 * last, last, 1.5 * last]] * prediction_length]), None


@pytest.fixture(autouse=True)
def fake_chronos(monkeypatch):
    monkeypatch.setitem(sys.modules, "chronos", types.SimpleNamespace(BaseChronosPipeline=FakeChronos))
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def make_project(tmp_path: Path, with_table=True, with_results=True) -> Path:
    """A small copy of the project: app.py, a daily table and the results files."""
    shutil.copy(APP, tmp_path / "app.py")
    idx = pd.date_range("2024-01-01", "2026-03-31", freq="D")
    target = pd.Series(np.arange(len(idx), dtype=float) % 50 * 1000 + 500, index=idx)
    if with_table:
        (tmp_path / "data" / "processed").mkdir(parents=True)
        t = pd.DataFrame({"target": target})
        t.loc[MISSING_DAY, "target"] = np.nan
        t.to_parquet(tmp_path / "data" / "processed" / "daily_model_table_20260101.parquet")
    if with_results:
        res = tmp_path / "results"
        res.mkdir()
        test_days = pd.date_range("2025-04-02", "2026-03-31", freq="D").drop(MISSING_DAY)
        preds = pd.DataFrame(
            {
                "actual": target.loc[test_days],
                "persistence": target.shift(1).loc[test_days],
                "Chronos": target.loc[test_days] * 0.9,
            },
            index=test_days,
        )
        preds.to_csv(res / "test_predictions.csv")
        pd.DataFrame(
            {
                "model": ["Chronos", "persistence"],
                "MAE_MWh": [100.0, 120.0],
                "RMSE_MWh": [150.0, 170.0],
                "MASE": [0.9, 1.0],
                "vs_persistence_%": [16.7, 0.0],
                "DM_p": [0.04, None],
            }
        ).to_csv(res / "test_metrics_final.csv", index=False)
    return tmp_path / "app.py"


def run_page(app_file: Path, page: str) -> AppTest:
    at = AppTest.from_file(str(app_file), default_timeout=60)
    at.run()
    if page != "Tomorrow's forecast" and len(at.sidebar.radio):
        at.sidebar.radio[0].set_value(page).run()
    return at


# ---------- normal inputs ----------
@pytest.mark.parametrize("page", ["Tomorrow's forecast", "Check a past day", "Model comparison", "About"])
def test_every_page_opens_without_errors(tmp_path, page):
    at = run_page(make_project(tmp_path), page)
    assert not at.exception


def test_tomorrow_forecast_is_for_the_day_after_the_latest_data(tmp_path):
    at = run_page(make_project(tmp_path), "Tomorrow's forecast")
    assert len(at.metric) == 3
    assert "31 March 2026" in at.markdown[0].value and "01 April 2026" in at.markdown[0].value
    # fake Chronos returns the last value, so median = latest day
    assert at.metric[0].value == at.metric[2].value


def test_past_day_shows_actual_and_both_forecasts(tmp_path):
    at = run_page(make_project(tmp_path), "Check a past day")
    at.date_input[0].set_value(pd.Timestamp("2025-06-01").date()).run()
    assert not at.exception
    assert [m.label for m in at.metric] == ["Actual", "Chronos", "Persistence"]


def test_comparison_page_shows_the_results_table(tmp_path):
    at = run_page(make_project(tmp_path), "Model comparison")
    assert len(at.dataframe) >= 1
    assert "MASE" in at.dataframe[0].value.columns


# ---------- missing data ----------
def test_missing_day_gives_a_message_not_a_crash(tmp_path):
    at = run_page(make_project(tmp_path), "Check a past day")
    at.date_input[0].set_value(MISSING_DAY.date()).run()
    assert not at.exception
    assert any("No forecast for this day" in i.value for i in at.info)


def test_forecast_never_negative_even_with_zero_history(tmp_path):
    app = make_project(tmp_path)
    t = pd.read_parquet(next((tmp_path / "data" / "processed").glob("*.parquet")))
    t["target"] = 0.0
    t.to_parquet(next((tmp_path / "data" / "processed").glob("*.parquet")))
    at = run_page(app, "Tomorrow's forecast")
    assert not at.exception
    assert not at.metric[0].value.startswith("-")


# ---------- invalid inputs ----------
def test_no_daily_table_shows_an_error(tmp_path):
    at = run_page(make_project(tmp_path, with_table=False), "Tomorrow's forecast")
    assert not at.exception
    assert any("No daily table found" in e.value for e in at.error)


def test_no_results_files_shows_a_warning(tmp_path):
    at = run_page(make_project(tmp_path, with_results=False), "Check a past day")
    assert not at.exception
    assert any("Run notebook 08 first" in w.value for w in at.warning)


def test_comparison_page_without_results_does_not_crash(tmp_path):
    at = run_page(make_project(tmp_path, with_results=False), "Model comparison")
    assert not at.exception


# ---------- fine-tuned model, pressure level and failures ----------
def add_final_results(app_file: Path) -> None:
    """Add the files saved by notebooks 10 and 11 to the small test project."""
    res = app_file.parent / "results"
    preds = pd.read_csv(res / "test_predictions.csv", index_col=0, parse_dates=True)
    pd.DataFrame({"actual": preds["actual"], "Chronos fine-tuned": preds["actual"] * 0.95}).to_csv(
        res / "chronos_finetuned_test_predictions.csv"
    )
    pd.DataFrame(
        {
            "model": ["persistence", "Chronos fine-tuned"],
            "MAE_MWh": [120.0, 90.0],
            "RMSE_MWh": [170.0, 140.0],
            "MASE": [1.0, 0.8],
            "vs_persistence_%": [0.0, 25.0],
            "band_10_90_%": [None, 80.4],
            "DM_p": [None, 0.03],
        }
    ).to_csv(res / "chronos_finetuned_test_metrics.csv", index=False)
    pd.DataFrame(
        {
            "model": ["Ensemble (tuned w)", "Chronos"],
            "MAE_MWh": [95.0, 100.0],
            "RMSE_MWh": [145.0, 150.0],
            "MASE": [0.85, 0.9],
            "vs_persistence_%": [20.8, 16.7],
            "DM_p": [0.04, 0.04],
        }
    ).to_csv(res / "ensemble_test_metrics.csv", index=False)


def test_fine_tuned_model_is_used_when_saved(tmp_path):
    app = make_project(tmp_path)
    (tmp_path / "models" / "chronos_bolt_small_finetuned").mkdir(parents=True)
    at = run_page(app, "Tomorrow's forecast")
    assert not at.exception
    assert at.metric[0].label.startswith("Chronos fine-tuned")


def test_past_day_and_comparison_include_fine_tuned_and_ensemble(tmp_path):
    app = make_project(tmp_path)
    add_final_results(app)
    at = run_page(app, "Check a past day")
    at.date_input[0].set_value(pd.Timestamp("2025-06-01").date()).run()
    assert [m.label for m in at.metric] == ["Actual", "Chronos fine-tuned", "Persistence"]
    at = run_page(app, "Model comparison")
    models = at.dataframe[0].value["model"].tolist()
    assert "Chronos fine-tuned" in models and "Ensemble (tuned w)" in models
    assert models[0] == "Chronos fine-tuned"  # sorted best first


def test_forecast_page_shows_pressure_level_and_estimate_warning(tmp_path):
    at = run_page(make_project(tmp_path), "Tomorrow's forecast")
    assert any(
        "Constraint pressure on" in m.value and any(w in m.value for w in ["Low", "Medium", "High"])
        for m in at.markdown
    )
    assert any("estimate, not a guaranteed outcome" in i.value for i in at.info)


def test_model_loading_failure_shows_error_not_crash(tmp_path, monkeypatch):
    class BrokenChronos:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise OSError("model files missing")

    monkeypatch.setitem(sys.modules, "chronos", types.SimpleNamespace(BaseChronosPipeline=BrokenChronos))
    at = run_page(make_project(tmp_path), "Tomorrow's forecast")
    assert not at.exception
    assert any("Could not load or run the forecasting model" in e.value for e in at.error)


def test_negative_values_in_history_never_give_negative_forecast(tmp_path):
    app = make_project(tmp_path)
    f = next((tmp_path / "data" / "processed").glob("*.parquet"))
    t = pd.read_parquet(f)
    t["target"] = -500.0
    t.to_parquet(f)
    at = run_page(app, "Tomorrow's forecast")
    assert not at.exception
    assert not at.metric[0].value.startswith("-")


# ---------- forecasting tomorrow when NESO data is a few days behind ----------
def make_recent_project(tmp_path: Path, days_behind: int = 10) -> Path:
    """Project whose daily table ends ``days_behind`` days before today."""
    app = make_project(tmp_path)
    f = next((tmp_path / "data" / "processed").glob("*.parquet"))
    t = pd.read_parquet(f)
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=days_behind)
    t.index = pd.date_range(end=end, periods=len(t), freq="D")
    t.to_parquet(f)
    return app


def test_forecast_is_for_tomorrow_when_data_is_recent(tmp_path):
    at = run_page(make_recent_project(tmp_path, days_behind=10), "Tomorrow's forecast")
    assert not at.exception
    tomorrow = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    assert at.radio(key="forecast_for").value.startswith("Tomorrow")  # tomorrow is the default choice
    assert f"{tomorrow:%d %B %Y}" in at.markdown[0].value
    assert "11 day(s) after the latest data" in at.markdown[0].value
    assert any("1-2 weeks late" in w.value for w in at.warning)  # explains the longer horizon
    assert not at.metric[0].value.startswith("-")


def test_can_switch_to_day_after_latest_data(tmp_path):
    at = run_page(make_recent_project(tmp_path, days_behind=10), "Tomorrow's forecast")
    at.radio(key="forecast_for").set_value(at.radio(key="forecast_for").options[1]).run()
    assert not at.exception
    assert "1 day(s) after the latest data" in at.markdown[0].value
    assert not any("1-2 weeks late" in w.value for w in at.warning)
