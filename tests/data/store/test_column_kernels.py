"""Native kernels of the slow columns against the old pandas code: longer series, ties, NaN, rank residual."""

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.data.context import _rank_residual
from nig_timenet_torch.data.custom_advanced import hurst_variance_scaling, variance_ratio_stat
from nig_timenet_torch.data.store import column_kernels as ck
from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.columns import catalog as _catalog  # noqa: F401

N = 1500


def make_bars(seed=0, n=N, vol_regime=True) -> Bars:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0, 0.01, n) * (1 + 2 * (rng.random(n) < 0.03) * vol_regime)
    close = 100 * np.exp(np.cumsum(ret))
    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    vol = rng.lognormal(5, 1, n)
    vol[100:104] = 0.0                                   # zero volume: the Amihud dollar volume becomes NaN
    ts = 1_700_000_000_000 // 900_000 * 900_000 + np.arange(n) * 900_000
    return Bars("X", "15m", {"ts": ts, "open": open_, "high": high, "low": low, "close": close, "volume": vol}, 900_000)


@pytest.mark.parametrize("name,params,old,settings", [
    ("vol_estimators", {"window": 20}, "vol_estimators", "vol_estimator_windows"),
    ("vol_estimators", {"window": 50}, "vol_estimators", "vol_estimator_windows"),
    ("mean_reversion", {"window": 60}, "mean_reversion", "mean_reversion_windows"),
    ("mean_reversion", {"window": 16}, "mean_reversion", "mean_reversion_windows"),
    ("jump", {"window": 20}, "jump", "jump_windows"),
    ("jump", {"window": 7}, "jump", "jump_windows"),
])
def test_native_columns_match_the_old_family(name, params, old, settings):
    bars = make_bars(1)
    comp, p = COLUMNS.resolve({"name": name, "params": params})
    outs = comp.decl["outputs"](p)
    got = np.asarray(comp.fn(bars, p)).reshape(bars.n, -1)
    ref = column_math.run_family(old, bars, outs, **{settings: (params["window"],)})
    warm = comp.decl["warmup"](p)
    diff = float(np.abs(got[warm:] - ref[warm:]).max())
    print(name, params, "max abs diff", diff)
    np.testing.assert_allclose(got[warm:], ref[warm:], rtol=1e-5, atol=1e-6, err_msg=name)


def test_hurst_and_variance_ratio_kernels_match_the_scalar_functions():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 0.01, 400)
    x[250:270] = 0.0                                      # a flat stretch: variance <= EPS windows
    w, q, taus = 30, 7, (1, 2, 4, 8)
    vr, hu = ck.variance_ratio(x, w, q), ck.hurst(x, w, taus)
    for i in range(w - 1, len(x)):
        win = x[i - w + 1:i + 1]
        a, b = variance_ratio_stat(win, q), hurst_variance_scaling(win, taus)
        assert (np.isnan(a) and np.isnan(vr[i])) or abs(a - vr[i]) < 1e-9, i
        assert (np.isnan(b) and np.isnan(hu[i])) or abs(b - hu[i]) < 1e-9, i


def test_roll_nan_windows_and_spread():
    x = np.arange(10, dtype=float)
    x[4] = np.nan
    m = ck.roll_mean(x, 3)
    assert np.isnan(m[:2]).all() and np.isnan(m[4:7]).all() and m[3] == pytest.approx(2.0) and m[7] == 6.0
    d = np.random.default_rng(0).normal(size=200)
    ref = pd.Series(d).rolling(10).apply(lambda v: np.sqrt(max(-np.cov(v[:-1], v[1:])[0, 1], 0)), raw=True)
    np.testing.assert_allclose(ck.roll_spread(d, 10), ref.to_numpy(), rtol=1e-10, equal_nan=True)


def test_rank_rows_and_residual_match_pandas_with_ties_and_nan():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 6, (40, 9)).astype(float)         # many ties
    x = rng.normal(size=(40, 9))
    y[3, :5] = np.nan
    x[7, 2] = np.nan
    x[9, :] = np.nan
    ok = np.isfinite(y) & np.isfinite(x)
    got = ck.rank_rows(y, ok)
    for i in range(40):
        if ok[i].any():
            np.testing.assert_allclose(got[i, ok[i]], pd.Series(y[i, ok[i]]).rank().to_numpy())
    np.testing.assert_allclose(ck.rank_residual(y, x, 4), _rank_residual(y, x, 4), rtol=1e-10, equal_nan=True)


def test_vol_estimators_keep_zero_where_undefined():
    bars = make_bars(2, n=80)
    comp, p = COLUMNS.resolve({"name": "vol_estimators", "params": {"window": 20}})
    got = np.asarray(comp.fn(bars, p)).reshape(bars.n, -1)
    assert np.isfinite(got).all() and (got[:19] == 0).all()
