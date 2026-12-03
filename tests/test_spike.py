"""Tests for spike labels and spike features (no leakage, sensible values)."""

import numpy as np
import pandas as pd
import pytest

from src.features.spike import SPIKE_FEATURES, add_spike_features, spike_label, spike_threshold


def toy_table(n=500, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D")
    target = pd.Series(rng.gamma(2.0, 5000.0, n), index=idx)
    t = pd.DataFrame({"target": target}, index=idx)
    t["target_lag1"] = target.shift(1)
    t["target_lag2"] = target.shift(2)
    t["target_lag7"] = target.shift(7)
    t["target_roll7_mean"] = target.shift(1).rolling(7, min_periods=2).mean()
    t["target_roll28_mean"] = target.shift(1).rolling(28, min_periods=14).mean()
    t["wind_mean_mw_lag1"] = rng.uniform(1000, 12000, n)
    t["wind_max_mw_lag1"] = t["wind_mean_mw_lag1"] * 1.3
    t["wind_share_pct_lag1"] = 30.0
    t["doy_sin"], t["doy_cos"], t["is_weekend"], t["is_bank_holiday"] = 0.0, 1.0, 0, 0
    return t


def test_threshold_uses_only_previous_days():
    t = toy_table()
    before = spike_threshold(t["target"])
    changed = t["target"].copy()
    changed.iloc[400] = 1e9
    after = spike_threshold(changed)
    assert before.iloc[400] == pytest.approx(after.iloc[400])   # the day itself is not in its own threshold
    assert after.iloc[401] > before.iloc[401]                   # but the next day's threshold sees it


def test_label_is_about_ten_percent_and_missing_at_start():
    lab = spike_label(toy_table()["target"])
    assert lab.iloc[:100].isna().all()                          # not enough history yet
    assert 0.03 < lab.dropna().mean() < 0.2
    assert set(lab.dropna().unique()) <= {0.0, 1.0}


def test_spike_features_do_not_use_the_same_day():
    t = toy_table()
    base = add_spike_features(t)
    t2 = t.copy()
    t2.loc[t2.index[300], "target"] = 1e9
    changed = add_spike_features(t2)
    feats = [c for c in SPIKE_FEATURES if c in base.columns and not c.startswith(("target_", "wind_", "doy", "is_"))]
    pd.testing.assert_frame_equal(base.loc[: t.index[300], feats], changed.loc[: t.index[300], feats])


def test_all_listed_features_exist_and_missing_column_raises():
    out = add_spike_features(toy_table())
    assert set(SPIKE_FEATURES) <= set(out.columns)
    with pytest.raises(KeyError):
        add_spike_features(toy_table().drop(columns="target_lag2"))
