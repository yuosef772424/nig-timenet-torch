"""ScalingSettings.anchor_days (owner 2026-12-07): close / volume scaled by the coin's trailing-year statistics,
updated once a day, instead of by each window's own."""
import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.data.scaling import anchor_params, calc_scale_params, process_windows
from nig_timenet_torch.data.settings import ScalingSettings

DAY = 86_400 * 10**9


def test_anchor_uses_only_whole_previous_days_and_is_shared_within_a_day():
    times = np.arange(0, 10 * DAY, DAY // 6)                       # 4 h bars over 10 days
    values = np.arange(len(times), dtype=float)
    end_idx = np.array([30, 31, 35, 36])                            # day 5 (bars 30..35) and day 6 (bar 36)
    c, s, ok = anchor_params(times, values, end_idx, days=3, method="robust", min_bars=6)
    assert ok.all()
    assert c[0] == c[1] == c[2]                                     # one day, one set of statistics
    assert (c[0], s[0]) == calc_scale_params(values[12:30], "robust")   # days 2..4, nothing of day 5
    assert (c[3], s[3]) == calc_scale_params(values[18:36], "robust")
    _, _, ok2 = anchor_params(times, values, np.array([3]), days=3, method="robust", min_bars=6)
    assert not ok2[0]                                               # day 0 has no history


def test_process_windows_applies_the_anchors_to_close_and_volume_only():
    rng = np.random.default_rng(0)
    w = np.abs(rng.normal(100, 5, (4, 8, 3)))
    cols = ["close", "volume", "RSI_14"]
    s = ScalingSettings()
    base = process_windows(w, cols, np.full(4, 100.0), np.full(4, 2.0), s)
    anch = {"price_level": (np.full(4, 90.0), np.full(4, 20.0)), "log_volume": (np.full(4, 4.0), np.full(4, 0.5))}
    x = process_windows(w, cols, np.full(4, 100.0), np.full(4, 2.0), s, anch)
    np.testing.assert_allclose(x[:, :, 0], np.clip((w[:, :, 0] - 90) / 20, -5, 5), rtol=1e-5)
    np.testing.assert_allclose(x[:, :, 1], np.clip((np.log1p(w[:, :, 1]) - 4) / 0.5, -5, 5), rtol=1e-5)
    np.testing.assert_array_equal(x[:, :, 2], base[:, :, 2])


def test_anchor_days_needs_window_scale_prices():
    with pytest.raises(ValueError):
        ScalingSettings(anchor_days=365, price_norm_mode="pct_change")
    with pytest.raises(ValueError):
        ScalingSettings(anchor_days=-1)
    assert pd.Timedelta(days=ScalingSettings(anchor_days=365).anchor_days).days == 365
