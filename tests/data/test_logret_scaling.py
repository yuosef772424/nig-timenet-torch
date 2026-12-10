"""ScalingSettings.price_norm_mode "logret" (owner 2026-12-10, "logret_std"): the price columns enter as unscaled log
returns against the previous close; the modular stem standardises them with TRAIN statistics."""
import numpy as np
import pytest

from nig_timenet_torch.data.scaling import logret_encode, process_windows
from nig_timenet_torch.data.settings import ScalingSettings


def test_logret_is_the_log_return_against_the_previous_close_and_ignores_the_window_scale():
    close = np.array([[100.0, 110.0, 99.0, 99.0]])
    high = close * 1.02
    raw = np.stack([close, high, close * 3], axis=2).astype("float32")          # close, high, a volume
    s = ScalingSettings(price_norm_mode="logret", clip_abs=0.0)
    x = process_windows(raw.copy(), ["close", "high", "volume"], np.array([1e9]), np.array([1e-9]), s)
    np.testing.assert_allclose(x[0, :, 0], np.log([1.0, 1.1, 0.9, 1.0]), atol=1e-6)
    np.testing.assert_allclose(x[0, 1:, 1], np.log(high[0, 1:] / close[0, :-1]), atol=1e-6)
    np.testing.assert_allclose(x[0, 0, 1], np.log(1.02), atol=1e-6)
    same = process_windows(raw * 7.0, ["close", "high", "volume"], np.array([1.0]), np.array([1.0]), s)
    np.testing.assert_allclose(same[:, :, :2], x[:, :, :2], atol=1e-5)              # scale free


def test_a_non_positive_price_gives_zero_not_nan():
    out = logret_encode(np.array([[[1.0], [0.0], [2.0]]]), np.array([[1.0, 0.0, 2.0]]))
    assert np.isfinite(out).all() and out[0, 1, 0] == 0 and out[0, 2, 0] == 0


def test_logret_cannot_be_anchored():
    with pytest.raises(ValueError, match="anchor_days"):
        ScalingSettings(price_norm_mode="logret", anchor_days=365)
