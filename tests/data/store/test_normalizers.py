"""Normalisers: parity with data/scaling.process_windows, statistics rows, batch independence, passthrough kinds."""

import numpy as np
import pytest
import torch

from nig_timenet_torch.data.scaling import process_windows, window_scale_params
from nig_timenet_torch.data.settings import ScalingSettings
from nig_timenet_torch.data.store.columns import KINDS
from nig_timenet_torch.data.store.normalize import apply_normalizer, fit_normalizer
from nig_timenet_torch.data.store.normalizers import NORMALIZERS, resolve

W = 32
# old column name -> (old kind via prefix, new kind)
COLS = [("close", "price_level"), ("SMA_10", "price_level"), ("RSI_14", "osc_0_100"), ("RET_1", "log_return"),
        ("CCI_14", "osc_signed"), ("NATR_14", "ratio"), ("volume", "volume"), ("ADX_14", "osc_0_100")]
NAMES = [c for c, _ in COLS]
KINDS_NEW = tuple(k for _, k in COLS)


def make_raw(n=6, t=W, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, t)), axis=1))
    raw = np.stack([close, close * 1.01, rng.uniform(20, 80, (n, t)), rng.normal(0, 0.01, (n, t)),
                    rng.normal(0, 80, (n, t)), rng.uniform(0.2, 2.0, (n, t)), rng.lognormal(8, 1, (n, t)),
                    np.full((n, t), 30.0)], axis=2)
    return raw.astype(np.float32)


def new_input(raw: np.ndarray) -> torch.Tensor:
    x = raw.copy()
    x[:, :, NAMES.index("volume")] = np.log1p(x[:, :, NAMES.index("volume")])   # the log_volume column holds log1p
    return torch.from_numpy(x)


@pytest.mark.parametrize("method", ["robust", "minmax"])
def test_window_scale_parity_with_process_windows(method):
    raw = make_raw()
    s = ScalingSettings(scaler_type=method)
    c, sc = window_scale_params(raw[:, :, 0], method)
    old = process_windows(raw.copy(), NAMES, c, sc, s)   # it works in place on float32 input
    spec = {"name": "window_scale", "params": {"window": W, "scaler": method, "price_ref": 0}}
    got = apply_normalizer(new_input(raw), KINDS_NEW, spec).numpy()
    assert got.shape == old.shape
    err = np.abs(got - old) / (1e-6 + np.abs(old))
    print("window_scale", method, "max rel diff", float(err.max()), "max abs", float(np.abs(got - old).max()))
    np.testing.assert_allclose(got, old, rtol=1e-5, atol=1e-5)
    assert (got[:, :, -1] == 0).all()                       # a constant column is zeroed


def test_pct_change_parity():
    raw = make_raw(seed=1)
    s = ScalingSettings(price_norm_mode="pct_change")
    c, sc = window_scale_params(raw[:, :, 0])
    old = process_windows(raw.copy(), NAMES, c, sc, s)   # it works in place on float32 input
    got = apply_normalizer(new_input(raw), KINDS_NEW, {"name": "pct_change", "params": {"window": W}}).numpy()
    np.testing.assert_allclose(got, old, rtol=1e-5, atol=1e-5)
    assert (got[:, 0, 0] == 0).all()


def test_only_the_last_stats_bars_feed_the_statistics():
    raw = make_raw(n=4, t=48, seed=2)
    spec = {"name": "window_scale", "params": {"window": W, "stats_bars": 16, "price_ref": 0}}
    x = new_input(raw)
    base = apply_normalizer(x, KINDS_NEW, spec)
    assert base.shape == (4, W, len(COLS))
    y = x.clone()
    y[:, :32, :] *= 3.0                                     # rows before the last 16: outside the statistics
    # the output rows 16..47 overlap the changed rows 16..31, so compare through the statistics only:
    z = x.clone()
    z[:, :16, :] *= 3.0                                     # rows 0..15 are neither statistics nor output
    assert torch.equal(apply_normalizer(z, KINDS_NEW, spec), base)
    w = x.clone()
    w[:, -3, :] *= 1.5                                      # inside both
    assert not torch.equal(apply_normalizer(w, KINDS_NEW, spec), base)
    # statistics rows decide the scale: output rows 16..31 changed, stats rows (32..47) untouched -> same scale
    only_out = apply_normalizer(y, KINDS_NEW, spec)
    assert torch.equal(only_out[:, 16:], base[:, 16:])


def test_cpu_matches_float64_numpy_reference():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, (5, 40, 3)) * [1.0, 50.0, 0.01] + [100.0, 0.0, 0.0]
    kinds = ("price_level", "osc_signed", "log_return")
    p = {"window": 24, "stats_bars": 40, "price_ref": 0, "clip": 0.0}
    got = apply_normalizer(torch.from_numpy(x), kinds, {"name": "window_scale", "params": p}).numpy()
    xo = x[:, -24:]
    q25, q50, q75 = np.percentile(x[:, :, 0], [25, 50, 75], axis=1)
    ref = np.empty_like(xo)
    scale = np.maximum(np.maximum(q75 - q25, np.abs(q50) * 1e-3), 1e-8)
    ref[:, :, 0] = (xo[:, :, 0] - q50[:, None]) / scale[:, None]
    for j in (1, 2):
        mag = 1.4826 * np.median(np.abs(x[:, :, j]), axis=1)
        ref[:, :, j] = xo[:, :, j] / mag[:, None]
    np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12)


def test_logret_std():
    rng = np.random.default_rng(4)
    x = rng.normal(0.001, 0.02, (3, 40, 2))
    got = apply_normalizer(torch.from_numpy(x), ("log_return", "flag"),
                           {"name": "logret_std", "params": {"window": 20, "stats_bars": 40, "clip": 0.0}}).numpy()
    np.testing.assert_allclose(got[:, :, 0], x[:, -20:, 0] / x[:, :, 0].std(axis=1)[:, None], rtol=1e-10)
    np.testing.assert_array_equal(got[:, :, 1], x[:, -20:, 1])


def test_batch_independence_and_cpu_gpu():
    x = new_input(make_raw(n=8, seed=5))
    spec = {"name": "window_scale", "params": {"window": W, "price_ref": 0}}
    whole = apply_normalizer(x, KINDS_NEW, spec)
    for i in (0, 3, 7):
        assert torch.equal(apply_normalizer(x[i:i + 1], KINDS_NEW, spec)[0], whole[i])
    perm = torch.randperm(8)
    assert torch.equal(apply_normalizer(x[perm], KINDS_NEW, spec), whole[perm])
    if torch.cuda.is_available():
        got = apply_normalizer(x.cuda(), KINDS_NEW, spec).cpu()
        torch.testing.assert_close(got, whole, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("name", ["window_scale", "pct_change", "logret_std", "none"])
def test_passthrough_kinds_and_cut(name):
    x = torch.randn(2, 20, 3, dtype=torch.float64) * 7
    kinds = ("flag", "time", "target")
    got = apply_normalizer(x, kinds, {"name": name, "params": {"window": 12}})
    assert got.shape == (2, 12, 3) and torch.equal(got, x[:, -12:])


def test_unknown_kind_and_shapes_raise():
    x = torch.randn(2, 20, 2)
    with pytest.raises(ValueError, match="no rule"):
        apply_normalizer(x, ("log_return", "mystery"), {"name": "window_scale", "params": {"window": 10}})
    with pytest.raises(ValueError, match="must be"):
        apply_normalizer(x, ("log_return", "ratio"), {"name": "window_scale", "params": {"window": 30}})
    with pytest.raises(ValueError, match="scaler"):
        resolve({"name": "window_scale", "params": {"window": 10, "scaler": "zscore"}})
    with pytest.raises(ValueError, match="window"):
        resolve({"name": "window_scale"})


def test_every_normalizer_covers_every_non_target_kind_and_fit_is_stateless():
    x = torch.randn(2, 16, len(KINDS)).abs() + 1.0
    for name in NORMALIZERS.names():
        spec = {"name": name, "params": {"window": 8}}
        assert fit_normalizer(x, KINDS, spec) == {}
        out = apply_normalizer(x, KINDS, spec, {})
        assert out.shape == (2, 8, len(KINDS))
        if name != "none":
            assert torch.isfinite(out).all() and float(out[:, :, :6].abs().max()) <= 5.0 + 1e-6 or name == "pct_change"


def test_non_finite_values_are_filled():
    x = torch.randn(2, 16, 2, dtype=torch.float64)
    x[0, 3, 0] = float("nan")
    x[1, 5, 1] = float("inf")
    out = apply_normalizer(x, ("log_return", "osc_signed"), {"name": "window_scale", "params": {"window": 16}})
    assert torch.isfinite(out).all() and float(out.abs().max()) <= 5.0


@pytest.mark.parametrize("name", ["window_scale", "pct_change", "logret_std"])
def test_unit_kind_is_centred_and_doubled(name):
    x = torch.rand(3, 12, 2, dtype=torch.float64)
    got = apply_normalizer(x, ("unit", "unit"), {"name": name, "params": {"window": 12}})
    torch.testing.assert_close(got, (x - 0.5) * 2.0)
