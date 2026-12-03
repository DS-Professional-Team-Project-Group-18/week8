"""Turn cleaned data into one row per UK day for modelling.

Rule against leakage: every feature in the row for day D uses data dated D-1 or
earlier, except calendar fields, which are known in advance.
"""

from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

DEFAULT_TZ = "Europe/London"  # set in config.yaml as ``timezone``
DAYS_PER_YEAR = 365.25


def to_uk_date(ts_utc: pd.Series, tz: str = DEFAULT_TZ) -> pd.Series:
    """Return the local calendar date of UTC timestamps.

    Parameters
    ----------
    ts_utc : pd.Series
        Time-zone-aware UTC timestamps.
    tz : str, optional
        Local time zone (config.yaml ``timezone``).

    Returns
    -------
    pd.Series
        Local dates at midnight, without a time zone.
    """
    return ts_utc.dt.tz_convert(tz).dt.tz_localize(None).dt.normalize()


def fill_short_gaps(df: pd.DataFrame, max_gap: int) -> pd.DataFrame:
    """Interpolate gaps of at most ``max_gap`` missing values; leave longer gaps missing.

    ``DataFrame.interpolate(limit=...)`` would fill the first values of a long
    gap too, so long gaps are masked again afterwards.

    Parameters
    ----------
    df : pd.DataFrame
        Regularly spaced data with missing values.
    max_gap : int
        Longest run of missing values to fill.

    Returns
    -------
    pd.DataFrame
        Data with only the short gaps filled.
    """
    filled = df.interpolate(limit=max_gap, limit_area="inside")
    for col in df.columns:
        missing = df[col].isna()
        run_id = (missing != missing.shift()).cumsum()
        run_length = missing.groupby(run_id).transform("sum")
        filled.loc[missing & (run_length > max_gap), col] = np.nan
    return filled


def aggregate_generation_daily(
    d2: pd.DataFrame, min_periods: int = 46, max_gap: int = 2, tz: str = DEFAULT_TZ
) -> pd.DataFrame:
    """Aggregate half-hourly generation into daily statistics per UK day.

    Parameters
    ----------
    d2 : pd.DataFrame
        Output of ``load_generation_mix`` (UTC ``DATETIME``, ``WIND``, ``GENERATION``, ...).
    min_periods : int, optional
        Days with fewer half-hours are dropped (a normal day has 48; clock-change
        days have 46 or 50).
    max_gap : int, optional
        Gaps of up to this many half-hours are interpolated; longer gaps stay missing.
    tz : str, optional
        Local time zone that defines the day.

    Returns
    -------
    pd.DataFrame
        One row per day: wind mean/max/min/std (MW), wind share of generation (%),
        total generation mean/max (MW) and wind-to-demand ratio.
    """
    cols = [c for c in ["WIND", "WIND_EMB", "GENERATION"] if c in d2.columns]
    s = d2.set_index("DATETIME")[cols].sort_index()
    full = pd.date_range(s.index.min(), s.index.max(), freq="30min")
    s = fill_short_gaps(s.reindex(full), max_gap)
    s["wind_total"] = s["WIND"] + s.get("WIND_EMB", 0)
    generation = s["GENERATION"].where(s["GENERATION"] > 0)  # zero generation would give an infinite share
    s["wind_share_pct"] = 100 * s["wind_total"] / generation
    s["date"] = to_uk_date(pd.Series(s.index, index=s.index), tz)
    g = s.groupby("date")
    daily = pd.DataFrame(
        {
            "n_periods": g["wind_total"].count(),
            "wind_mean_mw": g["wind_total"].mean(),
            "wind_max_mw": g["wind_total"].max(),
            "wind_min_mw": g["wind_total"].min(),
            "wind_std_mw": g["wind_total"].std(),
            "wind_share_pct": g["wind_share_pct"].mean(),
            "total_gen_mean_mw": g["GENERATION"].mean(),
            "total_gen_max_mw": g["GENERATION"].max(),
        }
    )
    daily = daily[daily["n_periods"] >= min_periods]
    daily["wind_to_demand"] = daily["wind_mean_mw"] / daily["total_gen_mean_mw"].where(daily["total_gen_mean_mw"] > 0)
    return daily


def aggregate_day_ahead_daily(d3: pd.DataFrame) -> pd.DataFrame:
    """Daily summary of day-ahead boundary pressure.

    Parameters
    ----------
    d3 : pd.DataFrame
        Output of ``load_day_ahead``.

    Returns
    -------
    pd.DataFrame
        Per day: maximum and mean utilisation, and the share of readings at or above 90%.
    """
    g = d3.groupby("date")["utilisation"]
    return pd.DataFrame(
        {
            "da_util_max": g.max(),
            "da_util_mean": g.mean(),
            "da_share_over_90pct": d3.assign(hi=d3["utilisation"] >= 0.9).groupby("date")["hi"].mean(),
        }
    )


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar fields for each date (known in advance, so no leakage).

    Parameters
    ----------
    df : pd.DataFrame
        Table with a daily ``DatetimeIndex``.

    Returns
    -------
    pd.DataFrame
        The same table with ``day_of_week``, ``month``, ``is_weekend``,
        ``is_bank_holiday`` (England) and ``doy_sin`` / ``doy_cos``.
    """
    idx = df.index
    gb = holidays.country_holidays("GB", subdiv="ENG", years=range(idx.year.min(), idx.year.max() + 1))
    df["day_of_week"] = idx.day_of_week
    df["month"] = idx.month
    df["is_weekend"] = (idx.day_of_week >= 5).astype(int)
    df["is_bank_holiday"] = [int(d in gb) for d in idx.date]
    doy = idx.day_of_year
    df["doy_sin"] = np.sin(2 * np.pi * doy / DAYS_PER_YEAR)
    df["doy_cos"] = np.cos(2 * np.pi * doy / DAYS_PER_YEAR)
    return df


def build_model_table(
    d1: pd.DataFrame,
    gen_daily: pd.DataFrame,
    da_daily: pd.DataFrame | None = None,
    lags: tuple[int, ...] = (1, 2, 7),
    windows: tuple[int, ...] = (7, 28),
) -> pd.DataFrame:
    """Build the daily modelling table (D4).

    Parameters
    ----------
    d1 : pd.DataFrame
        Output of ``load_constraint_breakdown``.
    gen_daily : pd.DataFrame
        Output of ``aggregate_generation_daily``.
    da_daily : pd.DataFrame, optional
        Output of ``aggregate_day_ahead_daily``.
    lags : tuple of int, optional
        Target lags in days.
    windows : tuple of int, optional
        Rolling-mean window lengths in days.

    Returns
    -------
    pd.DataFrame
        One row per day. ``target`` for day D is |thermal volume| on day D (MWh).
        All generation, day-ahead and target-history features are shifted so
        they use D-1 or earlier.
    """
    t = d1.set_index("date")[["thermal_volume_signed", "thermal_cost"]].sort_index()
    t = t.asfreq("D")
    t["target"] = t["thermal_volume_signed"].abs()
    past = gen_daily.reindex(t.index).shift(1).add_suffix("_lag1")
    t = t.join(past.drop(columns=["n_periods_lag1"]))
    for k in lags:
        t[f"target_lag{k}"] = t["target"].shift(k)
    for w in windows:
        t[f"target_roll{w}_mean"] = t["target"].shift(1).rolling(w, min_periods=max(2, w // 2)).mean()
    if da_daily is not None:
        t = t.join(da_daily.reindex(t.index).shift(1).add_suffix("_lag1"))
    return add_calendar(t)


def split_by_date(table: pd.DataFrame, split: dict) -> dict[str, pd.DataFrame]:
    """Chronological train / validation / test split with a one-day gap.

    Parameters
    ----------
    table : pd.DataFrame
        Daily modelling table.
    split : dict
        ``train_end``, ``val_start``, ``val_end``, ``test_start`` and ``test_end`` dates.

    Returns
    -------
    dict of str to pd.DataFrame
        ``"train"``, ``"val"`` and ``"test"`` parts of the table.

    Raises
    ------
    ValueError
        If the date ranges overlap or are out of order, or a part has no rows.
    """
    train_end = pd.Timestamp(split["train_end"])
    val_start, val_end = pd.Timestamp(split["val_start"]), pd.Timestamp(split["val_end"])
    test_start, test_end = pd.Timestamp(split["test_start"]), pd.Timestamp(split["test_end"])
    if not (train_end < val_start <= val_end < test_start <= test_end):
        raise ValueError(f"Split dates overlap or are out of order: {split}")
    parts = {
        "train": table.loc[:train_end],
        "val": table.loc[val_start:val_end],
        "test": table.loc[test_start:test_end],
    }
    empty = [name for name, part in parts.items() if part.empty]
    if empty:
        raise ValueError(f"No data in the {empty} period(s): check the split dates in config.yaml")
    return parts
