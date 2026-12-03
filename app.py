"""Team 18 app: next-day GB thermal constraint volume forecast.

Run from the project folder:
    streamlit run app.py

Final model: Chronos-Bolt (small) fine-tuned on the training years (notebook 11).
If the fine-tuned model folder is missing, the app falls back to the original
zero-shot Chronos. Results come from the files saved by notebooks 01-12.
Data: Supported by National Energy SO Open Data (NESO Open Data Licence).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import torch  # noqa: E402

RESULTS = ROOT / "results"
BASE_MODEL = "amazon/chronos-bolt-small"
FINETUNED_DIR = ROOT / "models" / "chronos_bolt_small_finetuned"
CONTEXT_DAYS = 512
MAX_HORIZON = 64  # Chronos-Bolt forecasts at most 64 days ahead

# Colours used in every chart
INK, TEAL, GREY = "#1f2933", "#0f766e", "#9aa5b1"
LEVEL_COLOUR = {"Low": "green", "Medium": "orange", "High": "red"}

st.set_page_config(page_title="GB Constraint Forecast", page_icon="⚡", layout="wide")


# ---------- loading (cached so the app stays fast) ----------
@st.cache_data
def load_table() -> pd.DataFrame:
    tables = sorted((ROOT / "data" / "processed").glob("daily_model_table_*.parquet"))
    if not tables:
        st.error("No daily table found. Run notebook 01 first.")
        st.stop()
    return pd.read_parquet(tables[-1]).asfreq("D")


def model_label() -> str:
    """Name of the model the app uses: fine-tuned Chronos if it has been saved, otherwise zero-shot."""
    return "Chronos fine-tuned" if FINETUNED_DIR.exists() else "Chronos"


@st.cache_resource
def load_chronos():
    from chronos import BaseChronosPipeline

    source = str(FINETUNED_DIR) if FINETUNED_DIR.exists() else BASE_MODEL
    return BaseChronosPipeline.from_pretrained(source, device_map="cpu", torch_dtype=torch.float32)


@st.cache_data
def load_csv(name: str, dates: bool = False) -> pd.DataFrame | None:
    path = RESULTS / name
    if not path.exists():
        return None
    if dates:
        return pd.read_csv(path, index_col=0, parse_dates=True)
    return pd.read_csv(path)


def chronos_forecast(history: pd.Series, horizon: int = 1) -> pd.DataFrame:
    """10%, median and 90% forecasts (MWh, never below 0) for each of the ``horizon`` days after ``history`` ends."""
    pipe = load_chronos()
    context = torch.tensor(history.tail(CONTEXT_DAYS).values, dtype=torch.float32)
    q, _ = pipe.predict_quantiles(context, prediction_length=horizon, quantile_levels=[0.1, 0.5, 0.9])
    values = np.asarray(q[0], dtype=float).reshape(-1, 3)[:horizon]
    days = pd.date_range(history.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    return pd.DataFrame(values, index=days, columns=["low", "mid", "high"]).clip(lower=0)


def pressure_level(value: float, history: pd.Series) -> str:
    """Low / Medium / High compared with the last 365 days (bottom, middle and top third)."""
    recent = history.dropna().tail(365)
    low_cut, high_cut = recent.quantile(1 / 3), recent.quantile(2 / 3)
    if value < low_cut:
        return "Low"
    return "Medium" if value < high_cut else "High"


def band_coverage() -> float | None:
    """Share of test days (%) where the actual value fell inside the final model's 10%-90% range."""
    m = load_csv("chronos_finetuned_test_metrics.csv")
    if m is None or "band_10_90_%" not in m.columns:
        return None
    row = m.loc[m["model"] == "Chronos fine-tuned", "band_10_90_%"]
    return float(row.iloc[0]) if len(row) and pd.notna(row.iloc[0]) else None


def test_predictions() -> pd.DataFrame | None:
    """Saved test-year forecasts, with the fine-tuned Chronos column added when available."""
    preds = load_csv("test_predictions.csv", dates=True)
    if preds is None:
        return None
    ft = load_csv("chronos_finetuned_test_predictions.csv", dates=True)
    if ft is not None and "Chronos fine-tuned" in ft.columns:
        preds = preds.join(ft[["Chronos fine-tuned"]])
    return preds


def final_comparison() -> pd.DataFrame | None:
    """Test-year scores of every model, including the ensemble and fine-tuned Chronos when saved."""
    test = load_csv("test_metrics_final.csv")
    if test is None:
        return None
    parts = [test]
    ens = load_csv("ensemble_test_metrics.csv")
    if ens is not None:
        parts.append(ens[ens["model"].str.startswith("Ensemble")])
    ft = load_csv("chronos_finetuned_test_metrics.csv")
    if ft is not None:
        parts.append(ft[ft["model"] == "Chronos fine-tuned"])
    cols = [c for c in ["model", "MAE_MWh", "RMSE_MWh", "MASE", "vs_persistence_%", "DM_p"] if c in test.columns]
    out = pd.concat(parts, ignore_index=True)[cols]
    return out.sort_values("MAE_MWh").reset_index(drop=True)


def mwh(x: float) -> str:
    return f"{x:,.0f} MWh"


def long_format(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Turn date-indexed columns into (date, series, MWh) rows for an Altair chart."""
    out = frame[columns].copy()
    out.index.name = "date"
    return out.reset_index().melt("date", var_name="series", value_name="MWh").dropna()


# Column names and number formats for the results tables
TABLE_FORMAT = {
    "model": st.column_config.TextColumn("Model"),
    "MAE_MWh": st.column_config.NumberColumn("MAE (MWh)", format="localized"),
    "RMSE_MWh": st.column_config.NumberColumn("RMSE (MWh)", format="localized"),
    "MASE": st.column_config.NumberColumn("MASE", format="%.3f"),
    "vs_persistence_%": st.column_config.NumberColumn("vs persistence (%)", format="%.1f"),
    "DM_p": st.column_config.NumberColumn("DM p-value", format="%.3f"),
}

table = load_table()
target = table["target"]
last_day = target.last_valid_index()
MODEL = model_label()

# ---------- sidebar ----------
PAGES = {"Tomorrow's forecast": "📈", "Check a past day": "🔎", "Model comparison": "📊", "About": "ℹ️"}
with st.sidebar:
    st.markdown("## ⚡ GB Constraint Forecast")
    st.caption("Next-day thermal constraint volume for Great Britain")
    page = st.radio("Page", list(PAGES), format_func=lambda p: f"{PAGES[p]}  {p}", label_visibility="collapsed")
    st.divider()
    st.caption(f"**Model:** {MODEL}  \n**Latest data:** {last_day:%d %b %Y}")
    st.caption("Team 18 · 7PAM2033 · University of Hertfordshire  \nSupported by National Energy SO Open Data")


# ---------- page 1: tomorrow ----------
if page == "Tomorrow's forecast":
    today = pd.Timestamp.today().normalize()
    tomorrow = today + pd.Timedelta(days=1)
    next_day = last_day + pd.Timedelta(days=1)
    gap = (tomorrow - last_day).days
    st.title("Next-day thermal constraint volume")

    options = [f"Day after latest data ({next_day:%d %b %Y})"]
    if 1 < gap <= MAX_HORIZON:
        options.insert(0, f"Tomorrow ({tomorrow:%d %b %Y})")
    choice = st.radio("Forecast for", options, horizontal=True, key="forecast_for")
    target_day = tomorrow if choice.startswith("Tomorrow") else next_day
    horizon = (target_day - last_day).days

    st.markdown(
        f"Latest NESO data: **{last_day:%A %d %B %Y}**. Forecast for **{target_day:%A %d %B %Y}** "
        f"({horizon} day(s) after the latest data)."
    )
    age = (today - last_day).days
    st.caption(f"Data freshness: the latest data is {age} day(s) old. Forecasts are made with {MODEL}.")
    if horizon > 1:
        st.warning(
            f"NESO publishes constraint data about 1-2 weeks late, so this forecast is {horizon} days ahead of "
            "the latest data. The model was tested on 1-day-ahead forecasts, so forecasts further ahead are "
            "less accurate and their range is wider.",
            icon="⏳",
        )
    elif gap > MAX_HORIZON:
        st.caption(
            f"Tomorrow is {gap} days after the latest data, too far ahead to forecast. "
            "Download the latest NESO data to forecast tomorrow."
        )

    with st.spinner("Running Chronos..."):
        try:
            path = chronos_forecast(target.loc[:last_day], horizon)
            low, mid, high = (float(path.iloc[-1][c]) for c in ["low", "mid", "high"])
        except Exception as e:  # noqa: BLE001 - any model problem (files missing, no internet) shows a message
            st.error(
                f"Could not load or run the forecasting model ({type(e).__name__}). "
                "Check the models folder or your internet connection."
            )
            st.stop()
    latest = float(target.loc[last_day])
    level = pressure_level(mid, target.loc[:last_day])

    c1, c2, c3 = st.columns(3)
    c1.metric(
        f"{MODEL} forecast (median)",
        mwh(mid),
        delta=f"{mid - latest:+,.0f} vs latest day",
        delta_color="off",
        border=True,
    )
    c2.metric("Likely range (10%-90%)", f"{low:,.0f} – {high:,.0f}", border=True)
    c3.metric("Latest day (persistence forecast)", mwh(latest), border=True)

    st.markdown(
        f"**Constraint pressure on {target_day:%d %b}:** :{LEVEL_COLOUR[level]}-badge[{level}] "
        "(compared with the last 365 days: bottom, middle or top third)"
    )

    # Chart: recent actual values, the forecast path and its 10%-90% range
    days = st.select_slider("Days of history to show", options=[30, 60, 90, 180, 365], value=60)
    recent = target.loc[:last_day].tail(days).rename("MWh").rename_axis("date").reset_index()
    fc = path.rename_axis("date").reset_index()
    when = alt.Tooltip("date:T", title="Date", format="%d %b %Y")
    actual_line = (
        alt.Chart(recent)
        .mark_line(color=INK, strokeWidth=1.6)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("MWh:Q", title="MWh"),
            tooltip=[when, alt.Tooltip("MWh:Q", title="Actual (MWh)", format=",.0f")],
        )
    )
    band = alt.Chart(fc).mark_area(color=TEAL, opacity=0.15).encode(x="date:T", y="low:Q", y2="high:Q")
    mid_line = alt.Chart(fc).mark_line(color=TEAL, strokeDash=[5, 4]).encode(x="date:T", y="mid:Q")
    whisker = alt.Chart(fc.tail(1)).mark_rule(color=TEAL, strokeWidth=2).encode(x="date:T", y="low:Q", y2="high:Q")
    point = (
        alt.Chart(fc.tail(1))
        .mark_point(color=TEAL, size=120, filled=True)
        .encode(
            x="date:T",
            y="mid:Q",
            tooltip=[
                when,
                alt.Tooltip("mid:Q", title="Forecast (MWh)", format=",.0f"),
                alt.Tooltip("low:Q", title="10% (MWh)", format=",.0f"),
                alt.Tooltip("high:Q", title="90% (MWh)", format=",.0f"),
            ],
        )
    )
    with st.container(border=True):
        st.markdown("**Recent days and the forecast** · black: actual · green: forecast with its 10%-90% range")
        st.altair_chart((band + actual_line + mid_line + whisker + point).properties(height=320), width="stretch")

    st.info(
        "This forecast is an estimate, not a guaranteed outcome. Sudden spikes (for example from outages "
        "or storms) are often missed, so use it as guidance alongside other information.",
        icon="ℹ️",
    )
    cover = band_coverage()
    if cover is not None:
        note = " (tested for 1-day-ahead forecasts; further ahead the range is less reliable)" if horizon > 1 else ""
        st.caption(f"On the test year the actual value fell inside the 10%-90% range on {cover:.0f}% of days{note}.")
    download = path.rename(columns={"low": "low_10pct_MWh", "mid": "median_MWh", "high": "high_90pct_MWh"})
    st.download_button(
        "Download forecast (CSV)",
        download.rename_axis("date").to_csv().encode(),
        file_name=f"constraint_forecast_{target_day:%Y%m%d}.csv",
        mime="text/csv",
    )

# ---------- page 2: past day ----------
elif page == "Check a past day":
    st.title("Check a past day")
    st.caption("Test year 2025-26: these days were never used to build or tune the models.")
    preds = test_predictions()
    if preds is None:
        st.warning("Run notebook 08 first (results/test_predictions.csv is missing).")
        st.stop()
    final = "Chronos fine-tuned" if "Chronos fine-tuned" in preds.columns else "Chronos"
    day = st.date_input(
        "Pick a day",
        value=preds.index[len(preds) // 2].date(),
        min_value=preds.index.min().date(),
        max_value=preds.index.max().date(),
        format="DD/MM/YYYY",
    )
    day = pd.Timestamp(day)
    if day not in preds.index:
        st.info("No forecast for this day (missing data). Pick another day.")
        st.stop()
    row = preds.loc[day]
    c1, c2, c3 = st.columns(3)
    c1.metric("Actual", mwh(row["actual"]), border=True)
    c2.metric(
        final, mwh(row[final]), delta=f"{row[final] - row['actual']:+,.0f} MWh error", delta_color="off", border=True
    )
    c3.metric(
        "Persistence",
        mwh(row["persistence"]),
        delta=f"{row['persistence'] - row['actual']:+,.0f} MWh error",
        delta_color="off",
        border=True,
    )

    window = preds.loc[day - pd.Timedelta(days=30) : day + pd.Timedelta(days=30)]
    show = st.multiselect("Models to show", [c for c in preds.columns if c != "actual"], default=[final, "persistence"])
    series = ["actual"] + show
    palette = [INK, TEAL, GREY, "#7c3aed", "#2563eb", "#d97706", "#db2777"]
    lines = (
        alt.Chart(long_format(window, series))
        .mark_line(strokeWidth=1.5)
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("MWh:Q", title="MWh"),
            color=alt.Color(
                "series:N",
                title=None,
                legend=alt.Legend(orient="top"),
                scale=alt.Scale(domain=series, range=palette[: len(series)]),
            ),
            tooltip=[
                alt.Tooltip("date:T", title="Date", format="%d %b %Y"),
                alt.Tooltip("series:N", title="Series"),
                alt.Tooltip("MWh:Q", format=",.0f"),
            ],
        )
    )
    marker = alt.Chart(pd.DataFrame({"date": [day]})).mark_rule(color=GREY, strokeDash=[4, 4]).encode(x="date:T")
    with st.container(border=True):
        st.markdown(f"**30 days either side of {day:%d %b %Y}** (dashed line = chosen day)")
        st.altair_chart((lines + marker).properties(height=320), width="stretch")

# ---------- page 3: comparison ----------
elif page == "Model comparison":
    st.title("How the models compare")
    st.caption(
        "Lower MAE is better. 'vs persistence' above 0 means better than 'tomorrow = today'. "
        "A DM p-value below 0.05 means the difference from persistence is statistically significant."
    )
    test = final_comparison()
    val = load_csv("model_comparison_val.csv")
    tab_test, tab_val = st.tabs(["Test year 2025-26 (final)", "Validation year 2024-25"])
    with tab_test:
        if test is None:
            st.info("Run notebook 08 to see the test-year results.")
        else:
            best = test.iloc[0]
            k1, k2, k3 = st.columns([1.5, 1, 1])
            k1.metric("Best model", best["model"], border=True)
            k2.metric("Test MAE", mwh(best["MAE_MWh"]), border=True)
            if "vs_persistence_%" in test.columns:
                k3.metric("Better than persistence by", f"{best['vs_persistence_%']:.1f}%", border=True)
            st.dataframe(
                test.round({"MAE_MWh": 0, "RMSE_MWh": 0}), hide_index=True, width="stretch", column_config=TABLE_FORMAT
            )

            group = test["model"].map(
                lambda m: (
                    "Chronos"
                    if m.startswith("Chronos")
                    else "Persistence"
                    if m == "persistence"
                    else "Ensemble"
                    if m.startswith("Ensemble")
                    else "Other"
                )
            )
            chart = (
                alt.Chart(test.assign(group=group))
                .mark_bar()
                .encode(
                    x=alt.X("MAE_MWh:Q", title="MAE (MWh), lower is better"),
                    y=alt.Y("model:N", sort=None, title=None),
                    color=alt.Color(
                        "group:N",
                        legend=None,
                        scale=alt.Scale(
                            domain=["Chronos", "Persistence", "Ensemble", "Other"],
                            range=[TEAL, GREY, "#7c3aed", "#2563eb"],
                        ),
                    ),
                    tooltip=["model", alt.Tooltip("MAE_MWh:Q", title="MAE (MWh)", format=",.1f")],
                )
            )
            pers = test.loc[test["model"] == "persistence", "MAE_MWh"]
            if len(pers):
                chart += (
                    alt.Chart(pd.DataFrame({"x": [pers.iloc[0]]}))
                    .mark_rule(color=INK, strokeDash=[4, 4])
                    .encode(x="x:Q")
                )
            with st.container(border=True):
                st.markdown("**Test-year MAE by model** (dashed line = persistence)")
                st.altair_chart(chart.properties(height=40 * len(test) + 20), width="stretch")
    with tab_val:
        if val is None:
            st.info("Run notebook 07 to see the validation-year results.")
        else:
            st.dataframe(
                val.round({"MAE_MWh": 0, "RMSE_MWh": 0}), hide_index=True, width="stretch", column_config=TABLE_FORMAT
            )
            st.caption("The validation year was used to choose and tune the models, so these scores are optimistic.")

# ---------- page 4: about ----------
else:
    st.title("About this app")
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.markdown(
            """
#### What it forecasts
The size of tomorrow's **thermal constraint volume** (MWh) in Great Britain: how much generation NESO has to
turn down or up because the network cannot carry it.

#### Model
**Chronos-Bolt (small)**, a pre-trained time-series model (Ansari et al., 2024), fine-tuned for 2 epochs on our
training years (2017-2024) and given the last 512 days of history. On the unseen test year 2025-26 it was
**6.1% better than persistence** ("tomorrow = today") on MAE, and the only model whose improvement was
statistically significant (Diebold-Mariano p = 0.045).

#### Pressure level
Low / Medium / High compares the forecast with the last 365 days (bottom, middle and top third).
"""
        )
    with right, st.container(border=True):
        st.markdown(
            """
#### Limits
Forecasts are estimates, not guaranteed outcomes. The models use only past data, so sudden spikes (outages,
storms) are often under-forecast. NESO publishes data 1-2 weeks late, so "tomorrow" is often several days
ahead of the latest data.

#### Other models tested
LSTM, SARIMAX, SARIMAX + LSTM hybrid (all tuned with Optuna), zero-shot Chronos, and an ensemble of Chronos
and the hybrid.

#### Data
NESO Constraint Breakdown, Historic GB Generation Mix and Day-Ahead Constraint Flows and Limits.
Supported by National Energy SO Open Data (NESO Open Data Licence).
"""
        )
    st.caption("Team 18 · 7PAM2033 Data Science Professional Team Project · University of Hertfordshire")
