"""Spike-day labels and extra features for the spike detector (notebook 12).

A spike day is a day whose volume is in the top 10% of the previous 365 days.
The threshold moves with the recent level, so the label still makes sense after
volumes roughly doubled from 2024-25.

Rule against leakage (as in build_features.py): every feature for day D uses
data dated D-1 or earlier, except calendar fields, which are known in advance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPIKE_QUANTILE = 0.9
SPIKE_WINDOW = 365

SPIKE_FEATURES = [
    "target_lag1",
    "target_lag2",
    "target_lag7",
    "target_roll7_mean",
    "target_roll28_mean",
    "lag1_vs_roll28",
    "change_1d",
    "volatility_7d",
    "max_7d",
    "spikes_last_28d",
    "wind_mean_mw_lag1",
    "wind_max_mw_lag1",
    "wind_change_1d",
    "wind_vs_roll28",
    "wind_share_pct_lag1",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_bank_holiday",
]


def spike_threshold(target: pd.Series, window: int = SPIKE_WINDOW, q: float = SPIKE_QUANTILE) -> pd.Series:
    """Spike threshold for each day: the ``q``-quantile of the previous ``window`` days.

    Parameters
    ----------
    target : pd.Series
        Daily target series.
    window : int, optional
        Number of previous days (day D itself is not included).
    q : float, optional
        Quantile (0.9 = top 10%).

    Returns
    -------
    pd.Series
        Threshold per day; missing until half a window of history exists.
    """
    return target.shift(1).rolling(window, min_periods=window // 2).quantile(q)


def spike_label(target: pd.Series, window: int = SPIKE_WINDOW, q: float = SPIKE_QUANTILE) -> pd.Series:
    """Label each day 1 (spike) if its volume is at or above its threshold, else 0.

    Parameters
    ----------
    target : pd.Series
        Daily target series.
    window : int, optional
        Days of history for the threshold.
    q : float, optional
        Threshold quantile.

    Returns
    -------
    pd.Series
        Labels named ``spike``; missing where the volume or threshold is unknown.
    """
    thr = spike_threshold(target, window, q)
    label = (target >= thr).astype(float)
    label[target.isna() | thr.isna()] = np.nan
    return label.rename("spike")


def add_spike_features(table: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the daily table with the extra spike features added.

    Parameters
    ----------
    table : pd.DataFrame
        Daily modelling table.

    Returns
    -------
    pd.DataFrame
        A copy with ``lag1_vs_roll28``, ``change_1d``, ``volatility_7d``, ``max_7d``,
        ``spikes_last_28d``, ``wind_change_1d`` and ``wind_vs_roll28`` added.

    Raises
    ------
    KeyError
        If a column needed to build the features is missing.
    """
    needed = ["target", "target_lag1", "target_lag2", "target_roll28_mean", "wind_mean_mw_lag1"]
    missing = [c for c in needed if c not in table.columns]
    if missing:
        raise KeyError(f"Columns missing from the model table: {missing}")
    t = table.copy()
    past = t["target"].shift(1)  # yesterday's volume: everything below uses D-1 or earlier
    t["lag1_vs_roll28"] = t["target_lag1"] / t["target_roll28_mean"].replace(0, np.nan)
    t["change_1d"] = t["target_lag1"] - t["target_lag2"]
    t["volatility_7d"] = past.rolling(7, min_periods=4).std()
    t["max_7d"] = past.rolling(7, min_periods=4).max()
    t["spikes_last_28d"] = spike_label(t["target"]).shift(1).rolling(28, min_periods=14).sum()
    wind = t["wind_mean_mw_lag1"]
    t["wind_change_1d"] = wind - wind.shift(1)
    t["wind_vs_roll28"] = wind / wind.rolling(28, min_periods=14).mean()
    return t
