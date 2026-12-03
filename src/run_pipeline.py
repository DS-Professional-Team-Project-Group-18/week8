"""Run the first stage of the pipeline on the latest (or pinned) data snapshot.

Steps: load and clean D1-D3 -> data quality report -> daily features ->
modelling table -> EDA summary -> baseline scores on validation and test.

Usage:
    python -m src.run_pipeline
"""

from __future__ import annotations

import pandas as pd

from src.config import ROOT, get_logger, load_config, project_path, setup_logging
from src.data import quality
from src.data.load import latest_snapshot, load_constraint_breakdown, load_day_ahead, load_generation_mix
from src.evaluation.metrics import diebold_mariano, mae, mase, rmse
from src.features.build_features import (
    aggregate_day_ahead_daily,
    aggregate_generation_daily,
    build_model_table,
    split_by_date,
)
from src.models.baselines import BASELINES

log = get_logger("pipeline")


FY_START_MONTH = 4  # NESO financial years run from April to March


def financial_year(d: pd.Timestamp) -> str:
    """Return the NESO financial year label of a date.

    Parameters
    ----------
    d : pd.Timestamp
        A date.

    Returns
    -------
    str
        Label such as ``"2017-18"`` (April 2017 to March 2018).
    """
    start = d.year if d.month >= FY_START_MONTH else d.year - 1
    return f"{start}-{str(start + 1)[-2:]}"


def eda_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Summarise the target per financial year.

    Parameters
    ----------
    table : pd.DataFrame
        Daily modelling table.

    Returns
    -------
    pd.DataFrame
        Per year: days, negative / zero / positive days and target mean, median and max (MWh).
    """
    t = table.dropna(subset=["thermal_volume_signed"]).copy()
    t["fy"] = [financial_year(d) for d in t.index]
    v = t["thermal_volume_signed"]
    return (
        t.assign(neg=v < 0, zero=v == 0, pos=v > 0)
        .groupby("fy")
        .agg(
            days=("target", "size"),
            negative_days=("neg", "sum"),
            zero_days=("zero", "sum"),
            positive_days=("pos", "sum"),
            target_mean_mwh=("target", "mean"),
            target_median_mwh=("target", "median"),
            target_max_mwh=("target", "max"),
        )
        .round(1)
    )


def score_baselines(table: pd.DataFrame, parts: dict) -> pd.DataFrame:
    """Score every baseline on the validation and test periods.

    Parameters
    ----------
    table : pd.DataFrame
        Daily modelling table with ``target``.
    parts : dict
        Output of ``split_by_date``.

    Returns
    -------
    pd.DataFrame
        One row per split and baseline: days, MAE, RMSE, MASE and DM p-value vs persistence.
    """
    y_train = parts["train"]["target"]
    preds = {name: fn(table["target"]) for name, fn in BASELINES.items()}
    rows = []
    for split in ["val", "test"]:
        idx = parts[split].index
        # score every baseline on the same days: target and all forecasts present
        common = table.loc[idx, "target"].notna()
        for p in preds.values():
            common &= p.loc[idx].notna()
        idx = idx[common.to_numpy()]
        y = table.loc[idx, "target"]
        if len(idx) == 0:
            log.warning("No target data in %s period yet", split)
            continue
        for name, p in preds.items():
            _, pval = diebold_mariano(y, p.loc[idx], preds["persistence"].loc[idx])
            rows.append(
                {
                    "split": split,
                    "model": name,
                    "days": int(y.notna().sum()),
                    "MAE_MWh": round(mae(y, p.loc[idx]), 1),
                    "RMSE_MWh": round(rmse(y, p.loc[idx]), 1),
                    "MASE": round(mase(y, p.loc[idx], y_train), 3),
                    "DM_vs_persistence_p": round(pval, 4) if name != "persistence" else None,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    """Run the pipeline and save the quality report, daily table, EDA summary and baseline scores.

    Raises
    ------
    DataQualityError
        If a data quality check FAILs (the report is saved first).
    """
    cfg = load_config()
    snap = latest_snapshot(ROOT / cfg["paths"]["raw"], cfg["data"].get("snapshot"))
    log.info("Using snapshot %s", snap.name)
    results = project_path(cfg["paths"]["results"])
    processed = project_path(cfg["paths"]["processed"])

    d1 = load_constraint_breakdown(snap / "constraint_breakdown")
    d2 = load_generation_mix(snap / "generation_mix")
    d3_dir = snap / "day_ahead_flows"
    d3 = load_day_ahead(d3_dir, cfg["data"]["limit_sentinel"]) if d3_dir.exists() else None

    dq = quality.run_all(d1, d2, d3)
    dq.to_csv(results / "dq_report.csv", index=False)
    log.info("Data quality:\n%s", dq.to_string(index=False))
    quality.raise_on_fail(dq)  # a FAIL stops the pipeline here

    gen_daily = aggregate_generation_daily(
        d2, cfg["data"]["min_periods_per_day"], cfg["data"]["max_interpolate_periods"], cfg["timezone"]
    )
    da_daily = aggregate_day_ahead_daily(d3) if d3 is not None else None
    table = build_model_table(
        d1, gen_daily, da_daily, tuple(cfg["features"]["lags"]), tuple(cfg["features"]["rolling_windows"])
    )
    stamp = snap.name.replace("snapshot_", "")
    table.to_parquet(processed / f"daily_model_table_{stamp}.parquet")
    log.info("Model table: %d days x %d columns", *table.shape)

    eda = eda_summary(table)
    eda.to_csv(results / "eda_by_financial_year.csv")
    log.info("Target by financial year:\n%s", eda.to_string())

    parts = split_by_date(table, cfg["split"])
    scores = score_baselines(table, parts)
    scores.to_csv(results / "baseline_metrics.csv", index=False)
    log.info("Baselines:\n%s", scores.to_string(index=False))


if __name__ == "__main__":
    setup_logging()
    main()
