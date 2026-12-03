"""Simple baseline forecasts that every model must be compared with.

Each function takes the daily target series and returns the forecast for each
day using only earlier days.
"""

from __future__ import annotations

import pandas as pd


def persistence(target: pd.Series) -> pd.Series:
    """Forecast day D with the value on D-1 (tomorrow = today).

    Parameters
    ----------
    target : pd.Series
        Daily target series.

    Returns
    -------
    pd.Series
        Forecasts on the same daily index (the first day is missing).
    """
    return target.shift(1)


def seasonal_naive(target: pd.Series, season: int = 7) -> pd.Series:
    """Forecast day D with the value on the same weekday last week.

    Parameters
    ----------
    target : pd.Series
        Daily target series.
    season : int, optional
        Season length in days (7 = one week).

    Returns
    -------
    pd.Series
        Forecasts on the same daily index.

    Raises
    ------
    ValueError
        If ``season`` is below 1.
    """
    if season < 1:
        raise ValueError("season must be at least 1 day")
    return target.shift(season)


def moving_average(target: pd.Series, window: int = 7) -> pd.Series:
    """Forecast day D with the mean of the previous ``window`` days.

    Parameters
    ----------
    target : pd.Series
        Daily target series.
    window : int, optional
        Number of previous days to average.

    Returns
    -------
    pd.Series
        Forecasts on the same daily index.

    Raises
    ------
    ValueError
        If ``window`` is below 1.
    """
    if window < 1:
        raise ValueError("window must be at least 1 day")
    return target.shift(1).rolling(window, min_periods=window).mean()


BASELINES = {
    "persistence": persistence,
    "seasonal_naive_7d": seasonal_naive,
    "moving_average_7d": moving_average,
}
