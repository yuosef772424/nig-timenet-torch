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
