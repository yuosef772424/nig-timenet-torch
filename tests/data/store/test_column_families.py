"""Custom-family columns: parity with data.custom_features on the same bars, kinds, leakage."""

import numpy as np
import pytest

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.data.custom_features import add_custom_features
from nig_timenet_torch.data.settings import CustomFeatureSettings
from nig_timenet_torch.data.store import column_engine as eng
from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.columns import COLUMNS, KINDS, Bars
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.reporter import BuildReporter
from nig_timenet_torch.data.store.settings import StoreSettings

OLD = {"returns": [1, 4], "range_windows": [20], "vol_windows": [[5, 20]], "volume_window": 20,
       "candle_structure": True, "time_features": True, "fractal_windows": [5], "rvi_windows": [14],
       "fisher_windows": [9], "vol_estimator_windows": [20], "mean_reversion_windows": [24], "jump_windows": [20],
       "supertrend_windows": [10], "rsi_divergence_windows": [14], "psar_enabled": True, "trend_age_windows": [5],
       "direction_consistency_windows": [20], "vol_asymmetry_windows": [20],
       "crash_rebound_regime": {"high_lookback": 60, "recent_window": 30, "drawdown_threshold": -0.3},
       "risk_adj_momentum_windows": [20], "ath_distance_enabled": True, "vol_term_structure_pairs": [[3, 30]]}
SPECS = [
    {"name": "returns", "params": {"h": 1}}, {"name": "returns", "params": {"h": 4}}, {"name": "range_rel"},
    {"name": "candle_structure"}, {"name": "position_in_range", "params": {"window": 20}},
    {"name": "vol_ratio", "params": {"short": 5, "long": 20}}, {"name": "volume_z", "params": {"window": 20}},
    {"name": "time_features"}, {"name": "fractal", "params": {"window": 5}}, {"name": "rvi", "params": {"window": 14}},
    {"name": "fisher", "params": {"window": 9}}, {"name": "vol_estimators", "params": {"window": 20}},
    {"name": "mean_reversion", "params": {"window": 24}}, {"name": "jump", "params": {"window": 20}},
    {"name": "supertrend", "params": {"window": 10}}, {"name": "rsi_divergence", "params": {"length": 14}},
    {"name": "psar"}, {"name": "trend_age", "params": {"window": 5}},
    {"name": "direction_consistency", "params": {"window": 20}}, {"name": "vol_asymmetry", "params": {"window": 20}},
    {"name": "crash_rebound_regime"}, {"name": "risk_adj_momentum", "params": {"window": 20}}, {"name": "ath_distance"},
    {"name": "vol_term_structure", "params": {"short": 3, "long": 30}},
]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    out = tmp_path_factory.mktemp("famstore") / "s"
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 6, "seed": 7}}, coins=("P1USDT", "P2USDT"),
                      out=str(out), workers=1)
    build_store(s, BuildReporter(2, out=lambda line: None))
    return open_store(out)


@pytest.mark.parametrize("frame", ["15m", "1h"])
def test_parity_with_add_custom_features(store, frame):
    view = FrameView(store, frame)
    eng.ensure(view, frame, SPECS, report=lambda line: None)
    s, e = view.span("P2USDT")
    cols = Bars("P2USDT", frame, view.bars("P2USDT"), view.frame_ms)
    old = add_custom_features(column_math.frame_of(cols), cfg.from_dict(CustomFeatureSettings, OLD), (frame,))
    worst = {}
    for spec in SPECS:
        comp, p = COLUMNS.resolve(spec)
        warm = comp.decl["warmup"](p)
        out = eng.load(view, frame, spec)
        assert tuple(out) == tuple(comp.decl["outputs"](p))
        for name, arr in out.items():
            got = np.asarray(arr[s:e], dtype=np.float64)
            assert np.isnan(got[:warm]).all() and np.isfinite(got[warm:]).all(), (name, warm)
            ref = old[name].to_numpy()[warm:]
            diff = float(np.abs(got[warm:] - ref).max())
            worst[name] = diff
            np.testing.assert_allclose(got[warm:], ref, rtol=2e-6, atol=1e-6, err_msg=name)
    print(frame, "max abs diff", max(worst.values()), max(worst, key=worst.get))


def test_kinds_of_every_column_are_in_the_vocabulary():
    for name in COLUMNS.names():
        comp = COLUMNS.get(name)
        try:
            p = comp.params()
        except TypeError:
            continue                          # a column with required params (targets) is checked by its own tests
        kinds = comp.decl["kinds"](p)
        assert len(kinds) == len(comp.decl["outputs"](p)) and set(kinds) <= set(KINDS), name


def _run(comp, p, cols, frame_ms):
    def resolver(spec):
        dc, dp = COLUMNS.resolve(spec)
        return dc.fn(Bars("", "", cols, frame_ms, resolver), dp)
    return np.asarray(comp.fn(Bars("", "", cols, frame_ms, resolver), p), dtype=np.float64)


def test_every_past_column_ignores_the_future(store):
    cols0 = {k: np.array(v) for k, v in store.bars("P1USDT").items()}
    n = len(cols0["ts"])
    t = n // 2
    seen = 0
    for name in COLUMNS.names():
        comp = COLUMNS.get(name)
        if comp.decl["look"] != "past" or comp.decl.get("scope") == "panel":
            continue
        p = comp.params()
        base = _run(comp, p, cols0, store.base_ms)
        cols = {k: v.copy() for k, v in cols0.items()}
        rng = np.random.default_rng(1)
        for k in ("open", "high", "low", "close", "volume"):
            cols[k][t + 1:] = cols[k][t + 1:] * (1 + rng.uniform(0.1, 1.0, n - t - 1))
        again = _run(comp, p, cols, store.base_ms)
        np.testing.assert_array_equal(np.nan_to_num(base[:t + 1], nan=-9.9), np.nan_to_num(again[:t + 1], nan=-9.9),
                                      err_msg=name)
        seen += 1
    assert seen >= 26


# ---- panel (cross-coin) columns ----
COINS = ("BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT")
PANEL_SPECS = [
    {"name": "market_return"}, {"name": "market_return", "params": {"period": 3}},
    {"name": "market_lag_return", "params": {"lag": 2}}, {"name": "market_correlation", "params": {"window": 20}},
    {"name": "market_beta", "params": {"window": 20}},
    {"name": "market_crash_rebound", "params": {"high_lookback": 40, "recent_window": 10, "drawdown_threshold": -0.02}},
    {"name": "breadth", "params": {"horizon": 6}}, {"name": "momentum_rank", "params": {"horizon": 6}},
    {"name": "orth_natr", "params": {"horizons": [1, 3, 6], "norm_window": 24, "min_assets": 4}},
]


@pytest.fixture(scope="module")
def market_store(tmp_path_factory):
    out = tmp_path_factory.mktemp("panelstore") / "s"
    s = StoreSettings(source={"name": "synthetic", "params": {"days": 6, "seed": 11}}, coins=COINS, out=str(out),
                      workers=1)
    build_store(s, BuildReporter(len(COINS), out=lambda line: None))
    return open_store(out)


def _old_columns(view: FrameView, frame: str) -> dict:
    """The old cross-asset columns of every coin, built from the SAME frame bars of the store."""
    from nig_timenet_torch.data.context import (
        add_breadth,
        add_market_context,
        add_orth,
        add_rank,
        build_breadth,
        build_orth,
        build_rank,
        market_return_frame,
    )
    from nig_timenet_torch.data.settings import FeatureSettings, ScalingSettings, WindowSettings
    f = cfg.from_dict(FeatureSettings, {
        "market": {"return_periods": [1, 3], "corr_windows": [20], "beta_windows": [20], "lag_windows": [2],
                   "crash_rebound_regime": {"high_lookback": 40, "recent_window": 10, "drawdown_threshold": -0.02}},
        "breadth": {"horizons": [6]}, "momentum_rank": {"enabled": True, "horizons": [6]},
        "orth_natr": {"horizons": [1, 3, 6], "min_assets": 4}})
    w = cfg.from_dict(WindowSettings, {"tf_order": [frame], "window_sizes": {frame: 24}})
    data = {n: {frame: column_math.frame_of(Bars(n, frame, view.bars(n), view.frame_ms))} for n in view.coins}
    market = {frame: market_return_frame(data["BTCUSDT"][frame], f)}
    breadth, rank = build_breadth(data, f, (frame,)), build_rank(data, f, (frame,))
    orth = build_orth(data, f, w, cfg.from_dict(ScalingSettings, {}))
    out = {}
    for n, d in data.items():
        dfs = add_market_context(d, market, n == "BTCUSDT", f)
        dfs = add_rank(dfs, rank.get(n), f)
        dfs = add_breadth(dfs, breadth, f)
        out[n] = add_orth(dfs, orth.get(n), f)[frame]
    return out


@pytest.mark.parametrize("frame", ["15m", "1h"])
def test_panel_parity_with_context(market_store, frame):
    view = FrameView(market_store, frame)
    eng.ensure(view, frame, PANEL_SPECS, report=lambda line: None)
    old = _old_columns(view, frame)
    worst = 0.0
    for spec in PANEL_SPECS:
        comp, p = COLUMNS.resolve(spec)
        warm = comp.decl["warmup"](p)
        out = eng.load(view, frame, spec)
        for name, arr in out.items():
            for coin in view.coins:
                s, e = view.span(coin)
                got = np.asarray(arr[s:e], dtype=np.float64)
                assert np.isnan(got[:warm]).all() and np.isfinite(got[warm:]).all(), (name, coin)
                ref = old[coin][name].to_numpy()[warm:]
                worst = max(worst, float(np.abs(got[warm:] - ref).max()))
                np.testing.assert_allclose(got[warm:], ref, rtol=2e-6, atol=1e-6, err_msg=f"{name} {coin}")
    print(frame, "panel max abs diff", worst)


def test_panel_columns_are_causal_across_coins(market_store):
    """Changing ONE coin's bars after time t leaves every coin's values at or before t unchanged."""
    frame = "15m"
    view = FrameView(market_store, frame)
    bars = {n: {k: np.array(v) for k, v in view.bars(n).items()} for n in view.coins}
    n_rows = len(bars["BBBUSDT"]["ts"])
    t = n_rows // 2
    t_ts = bars["BBBUSDT"]["ts"][t]
    for spec in PANEL_SPECS:
        comp, p = COLUMNS.resolve(spec)
        base = comp.fn({n: Bars(n, frame, c, view.frame_ms) for n, c in bars.items()}, p)
        changed = {n: {k: v.copy() for k, v in c.items()} for n, c in bars.items()}
        rng = np.random.default_rng(2)
        late = changed["BBBUSDT"]["ts"] > t_ts
        for k in ("open", "high", "low", "close", "volume"):
            changed["BBBUSDT"][k][late] *= 1 + rng.uniform(0.1, 1.0, int(late.sum()))
        again = comp.fn({n: Bars(n, frame, c, view.frame_ms) for n, c in changed.items()}, p)
        for n in bars:
            keep = bars[n]["ts"] <= t_ts
            np.testing.assert_array_equal(np.nan_to_num(np.asarray(base[n])[keep], nan=-9.9),
                                          np.nan_to_num(np.asarray(again[n])[keep], nan=-9.9),
                                          err_msg=f"{comp.name} {n}")


def test_every_panel_column_is_covered_and_reference_absent_gives_zeros(market_store):
    panel_names = {n for n in COLUMNS.names() if COLUMNS.get(n).decl.get("scope") == "panel"}
    assert panel_names == {s["name"] for s in PANEL_SPECS}
    view = FrameView(market_store, "1h")
    panel = {n: Bars(n, "1h", view.bars(n), view.frame_ms) for n in view.coins if n != "BTCUSDT"}
    comp, p = COLUMNS.resolve({"name": "market_correlation"})
    res = comp.fn(panel, p)
    assert set(res) == set(panel) and all((v == 0).all() for v in res.values())
