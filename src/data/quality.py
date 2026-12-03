"""Data quality checks from the Test Plan. Each check returns PASS, WARN or FAIL.

A FAIL stops the pipeline (``src.run_pipeline`` raises ``DataQualityError``);
a WARN must be explained in the Data Management Plan.

Duplicate checks look at the raw files: the loaders count the duplicate rows
they remove (``df.attrs["raw_duplicates"]``), and the report shows that number,
not only the clean result.
"""

from __future__ import annotations

import pandas as pd

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
MAX_MISSING_DAY_SHARE = 0.01  # over 1% of days missing is a FAIL (Test Plan)


class DataQualityError(RuntimeError):
    """Raised when a data quality check FAILs, so the pipeline stops."""


def _row(dataset: str, check: str, status: str, detail: str) -> dict:
    """Return one row of the data quality report."""
    return {"dataset": dataset, "check": check, "status": status, "detail": detail}


def _require(df: pd.DataFrame, name: str, columns: list[str]) -> None:
    """Raise a clear error if ``df`` is empty or misses a needed column."""
    if df is None or df.empty:
        raise ValueError(f"{name} is empty: check the downloaded files")
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"{name} is missing columns {missing}")


def _raw_duplicates_row(dataset: str, df: pd.DataFrame, what: str) -> dict:
    """WARN if the loader removed duplicate rows from the raw files, else PASS."""
    removed = int(df.attrs.get("raw_duplicates", 0))
    status = PASS if removed == 0 else WARN
    return _row(
        dataset, f"duplicate {what} in raw files", status, f"{removed} duplicate rows found and removed while loading"
    )


def check_constraint_breakdown(d1: pd.DataFrame) -> list[dict]:
    """Run the checks for the daily constraint breakdown (D1).

    Parameters
    ----------
    d1 : pd.DataFrame
        Output of ``load_constraint_breakdown``.

    Returns
    -------
    list of dict
        One report row per check.

    Raises
    ------
    ValueError
        If ``d1`` is empty.
    KeyError
        If ``date`` or ``thermal_volume_signed`` is missing.
    """
    _require(d1, "D1 constraint breakdown", ["date", "thermal_volume_signed"])
    out = []
    full = pd.date_range(d1["date"].min(), d1["date"].max(), freq="D")
    missing = full.difference(d1["date"])
    # a few missing days are dropped and logged (Test Plan); over 1% of days is a FAIL
    gap_status = PASS if len(missing) == 0 else (WARN if len(missing) <= MAX_MISSING_DAY_SHARE * len(full) else FAIL)
    out.append(
        _row(
            "D1",
            "one row per day, no gaps",
            gap_status,
            f"{len(d1)} days; {len(missing)} missing" + (f" e.g. {missing[0].date()}" if len(missing) else ""),
        )
    )
    out.append(_raw_duplicates_row("D1", d1, "dates"))
    dup = int(d1["date"].duplicated().sum())
    out.append(_row("D1", "duplicate dates after cleaning", PASS if dup == 0 else FAIL, f"{dup} duplicates"))
    na = int(d1["thermal_volume_signed"].isna().sum())
    out.append(_row("D1", "missing thermal volume", PASS if na == 0 else WARN, f"{na} missing"))
    v = d1["thermal_volume_signed"]
    out.append(
        _row(
            "D1",
            "sign of thermal volume",
            WARN if (v < 0).any() else PASS,
            f"{int((v < 0).sum())} negative, {int((v == 0).sum())} zero, "
            f"{int((v > 0).sum())} positive days; min {v.min():,.0f}, max {v.max():,.0f}",
        )
    )
    return out


def check_generation_mix(d2: pd.DataFrame) -> list[dict]:
    """Run the checks for the half-hourly generation mix (D2).

    Parameters
    ----------
    d2 : pd.DataFrame
        Output of ``load_generation_mix``.

    Returns
    -------
    list of dict
        One report row per check.

    Raises
    ------
    ValueError
        If ``d2`` is empty.
    KeyError
        If ``DATETIME`` is missing.
    """
    _require(d2, "D2 generation mix", ["DATETIME"])
    out = []
    t = d2["DATETIME"]
    full = pd.date_range(t.min(), t.max(), freq="30min")
    gaps = len(full.difference(t))
    out.append(_row("D2", "no missing half-hours", PASS if gaps == 0 else WARN, f"{gaps} missing"))
    out.append(_raw_duplicates_row("D2", d2, "timestamps"))
    dup = int(t.duplicated().sum())
    out.append(_row("D2", "duplicate timestamps after cleaning", PASS if dup == 0 else FAIL, f"{dup} duplicates"))
    num = d2.select_dtypes("number")
    neg_cols = [
        c for c in ["WIND", "WIND_EMB", "GENERATION", "SOLAR", "NUCLEAR", "GAS"] if c in num and (num[c] < 0).any()
    ]
    out.append(
        _row(
            "D2",
            "no negative generation",
            PASS if not neg_cols else WARN,
            "none" if not neg_cols else f"negative in {neg_cols}",
        )
    )
    zero_gen = int((d2["GENERATION"] == 0).sum()) if "GENERATION" in d2 else 0
    out.append(
        _row(
            "D2",
            "no zero total generation",
            PASS if zero_gen == 0 else WARN,
            f"{zero_gen} half-hours with zero generation (wind share set to missing)",
        )
    )
    for col in ["WIND", "GENERATION"]:
        na = int(d2[col].isna().sum()) if col in d2 else -1
        out.append(
            _row(
                "D2",
                f"missing {col}",
                FAIL if na < 0 else (PASS if na == 0 else WARN),
                "column absent" if na < 0 else f"{na} missing",
            )
        )
    return out


def check_day_ahead(d3: pd.DataFrame) -> list[dict]:
    """Run the checks for the cleaned day-ahead flows and limits (D3).

    A timestamp may appear twice only on the night the clocks go back (the
    01:00-01:59 hour happens twice in local time); anywhere else it is a FAIL.

    Parameters
    ----------
    d3 : pd.DataFrame
        Output of ``load_day_ahead``.

    Returns
    -------
    list of dict
        One report row per check.

    Raises
    ------
    ValueError
        If ``d3`` is empty.
    KeyError
        If a needed column is missing.
    """
    _require(d3, "D3 day-ahead flows", ["group", "timestamp_local", "limit_mw", "date"])
    out = [_raw_duplicates_row("D3", d3, "rows")]
    repeated = d3[d3.duplicated(["group", "timestamp_local"])]
    ts = repeated["timestamp_local"]
    clock_change = (ts.dt.month == 10) & (ts.dt.day_of_week == 6) & (ts.dt.day >= 25) & (ts.dt.hour == 1)
    bad = int((~clock_change).sum())
    out.append(
        _row(
            "D3",
            "unique (group, timestamp) apart from clock changes",
            PASS if bad == 0 else FAIL,
            f"{bad} unexpected repeats; {int(clock_change.sum())} repeated clock-change readings kept",
        )
    )
    na_lim = int(d3["limit_mw"].isna().sum())
    out.append(
        _row(
            "D3", "missing or sentinel limits", PASS if na_lim == 0 else WARN, f"{na_lim} limits missing after cleaning"
        )
    )
    groups = d3.groupby("date")["group"].nunique()
    out.append(
        _row(
            "D3",
            "constraint groups per day",
            PASS if groups.nunique() == 1 else WARN,
            f"{groups.min()}-{groups.max()} groups per day; {d3['group'].nunique()} in total",
        )
    )
    out.append(_row("D3", "date range", PASS, f"{d3['date'].min().date()} to {d3['date'].max().date()}"))
    return out


def run_all(d1: pd.DataFrame, d2: pd.DataFrame, d3: pd.DataFrame | None) -> pd.DataFrame:
    """Run every check and return one table of results.

    Parameters
    ----------
    d1, d2 : pd.DataFrame
        Cleaned constraint breakdown and generation mix.
    d3 : pd.DataFrame or None
        Cleaned day-ahead data, or None if it was not downloaded.

    Returns
    -------
    pd.DataFrame
        Columns ``dataset``, ``check``, ``status`` and ``detail``.
    """
    rows = check_constraint_breakdown(d1) + check_generation_mix(d2)
    if d3 is not None:
        rows += check_day_ahead(d3)
    return pd.DataFrame(rows)


def raise_on_fail(report: pd.DataFrame) -> None:
    """Stop the pipeline if any check FAILed.

    Parameters
    ----------
    report : pd.DataFrame
        Output of ``run_all``.

    Raises
    ------
    DataQualityError
        If at least one row has status FAIL.
    """
    failed = report[report["status"] == FAIL]
    if len(failed):
        lines = "; ".join(f"{r.dataset} {r.check}: {r.detail}" for r in failed.itertuples())
        raise DataQualityError(f"Data quality FAIL - pipeline stopped. {lines}")
