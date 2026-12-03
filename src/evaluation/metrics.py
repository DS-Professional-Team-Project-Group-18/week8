"""Forecast metrics: MAE, RMSE, MASE, skill score and the Diebold-Mariano test.

Every metric ignores days where the actual value or a forecast is missing.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

MIN_DM_DAYS = 3  # the Diebold-Mariano test needs at least this many days


def _clean(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Return the two arrays without days where either value is missing."""
    a, b = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"Length mismatch: {a.shape} vs {b.shape}")
    keep = ~(np.isnan(a) | np.isnan(b))
    if not keep.any():
        raise ValueError("No overlapping non-missing values to score")
    return a[keep], b[keep]


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Mean absolute error.

    Parameters
    ----------
    y_true, y_pred : array-like
        Actual values and forecasts (same length).

    Returns
    -------
    float
        Mean of |actual - forecast|, in the units of the data (MWh).

    Raises
    ------
    ValueError
        If the lengths differ or no day has both values.
    """
    a, b = _clean(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Root mean squared error.

    Parameters
    ----------
    y_true, y_pred : array-like
        Actual values and forecasts (same length).

    Returns
    -------
    float
        Square root of the mean squared error (MWh). Punishes big misses more than MAE.

    Raises
    ------
    ValueError
        If the lengths differ or no day has both values.
    """
    a, b = _clean(y_true, y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mase(y_true: ArrayLike, y_pred: ArrayLike, y_train: ArrayLike, m: int = 1) -> float:
    """Mean absolute scaled error.

    The forecast MAE is divided by the average size of the day-to-day change
    (``m`` days apart) in the training series. MASE below 1 means the forecast
    errors are smaller than that typical change.

    Parameters
    ----------
    y_true, y_pred : array-like
        Actual values and forecasts (same length).
    y_train : array-like
        Training-period actual values, used only for the scale.
    m : int, optional
        Step of the naive forecast used for the scale (1 = yesterday).

    Returns
    -------
    float
        MAE divided by the training scale.

    Raises
    ------
    ValueError
        If the training series is too short or constant, or the inputs do not match.
    """
    tr = np.asarray(y_train, dtype=float)
    tr = tr[~np.isnan(tr)]
    if len(tr) <= m:
        raise ValueError("Training series too short for MASE")
    scale = np.mean(np.abs(tr[m:] - tr[:-m]))
    if scale == 0:
        raise ValueError("MASE scale is zero (constant training series)")
    return mae(y_true, y_pred) / scale


def skill_score(y_true: ArrayLike, y_pred: ArrayLike, y_baseline: ArrayLike) -> float:
    """Skill score 1 - MAE(model) / MAE(baseline).

    Parameters
    ----------
    y_true, y_pred, y_baseline : array-like
        Actual values, model forecasts and baseline forecasts.

    Returns
    -------
    float
        Above 0 means better than the baseline (0.06 = 6% lower MAE).

    Raises
    ------
    ValueError
        If the baseline has zero error (the score is undefined) or the inputs do not match.
    """
    base = mae(y_true, y_baseline)
    if base == 0:
        raise ValueError("Baseline MAE is zero, so the skill score is undefined")
    return 1 - mae(y_true, y_pred) / base


def diebold_mariano(y_true: ArrayLike, pred_a: ArrayLike, pred_b: ArrayLike) -> tuple[float, float]:
    """Diebold-Mariano test on absolute errors for one-step forecasts.

    Parameters
    ----------
    y_true : array-like
        Actual values.
    pred_a, pred_b : array-like
        Forecasts of the two models being compared.

    Returns
    -------
    tuple of float
        (statistic, two-sided p-value). A negative statistic means model A has
        smaller errors than model B; p below 0.05 means the difference is significant.

    Raises
    ------
    ValueError
        If the lengths differ or fewer than ``MIN_DM_DAYS`` days have all three values.
    """
    a, pa, pb = (np.asarray(x, dtype=float) for x in (y_true, pred_a, pred_b))
    if not (a.shape == pa.shape == pb.shape):
        raise ValueError(f"Length mismatch: {a.shape}, {pa.shape}, {pb.shape}")
    keep = ~(np.isnan(a) | np.isnan(pa) | np.isnan(pb))  # same days for both forecasts
    if keep.sum() < MIN_DM_DAYS:
        raise ValueError("Too few overlapping days for the Diebold-Mariano test")
    a, pa, pb = a[keep], pa[keep], pb[keep]
    d = np.abs(a - pa) - np.abs(a - pb)
    n = len(d)
    var = np.var(d, ddof=1) / n
    if var == 0:
        return 0.0, 1.0
    stat = float(np.mean(d) / math.sqrt(var))
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(stat) / math.sqrt(2))))
    return stat, float(p)
