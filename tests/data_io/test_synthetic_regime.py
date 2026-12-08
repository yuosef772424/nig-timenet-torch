"""E5 (data_io/synthetic_regime.py): a panel whose signal flips with an observable market regime; known answers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.core.schema import LAST_COLUMNS
from nig_timenet_torch.data_io.artifact_writer import write_artifact
from nig_timenet_torch.data_io.environments import main as envs_main
from nig_timenet_torch.data_io.loading import LoaderSettings, load_dataset
from nig_timenet_torch.data_io.synthetic import ORACLE_PREFIX, oracle_keys
from nig_timenet_torch.data_io.synthetic_panel import PanelSyntheticSettings, build_panel_synthetic
from nig_timenet_torch.data_io.synthetic_regime import (
    RegimeSyntheticSettings,
    build_regime_synthetic,
    regime_path,
)
from nig_timenet_torch.stats import metrics
from nig_timenet_torch.workflow import run_common

SHA = "0" * 40
DEFAULT = RegimeSyntheticSettings(n_coins=24, n_bars=2400, seed=1)      # E5 defaults, a small panel
#: sha256 over the array entries (sorted keys) of build_panel_synthetic(PanelSyntheticSettings(n_coins=6,
#: n_bars=400, seed=1)), measured on the code BEFORE the E5 refactor of synthetic_panel.py
E4_DIGEST = "c9868f8590a948234750f4a42b2c78ae8347617f0b76145475e61e514d7c9c70"


def _digest(ds):
    h = hashlib.sha256()
    for k in sorted(ds):
        if isinstance(ds[k], np.ndarray):
            h.update(k.encode())
            h.update(np.ascontiguousarray(ds[k]).tobytes())
    return h.hexdigest()


def _ts(ds):
    return np.asarray(ds["last_candles"])[:, LAST_COLUMNS.index("timestamp")].astype(np.int64)


def _rank_ic_of_fit(ds, columns):
    """Rank IC inside the timestamp of the least-squares prediction of the close label from ``columns``."""
    y = np.asarray(ds["y_close_reg"], np.float64)
    a = np.stack(columns, axis=1)
    w = np.linalg.lstsq(a, y, rcond=None)[0]
    return metrics.rank_ic(y, a @ w, _ts(ds)), w


@pytest.fixture(scope="module")
def e5():
    return build_regime_synthetic(DEFAULT)


def test_same_settings_and_seed_give_identical_arrays():
    s = RegimeSyntheticSettings(n_coins=4, n_bars=300, seed=7)
    a, b = build_regime_synthetic(s), build_regime_synthetic(s)
    assert _digest(a) == _digest(b)
    assert _digest(a) != _digest(build_regime_synthetic(RegimeSyntheticSettings(n_coins=4, n_bars=300, seed=8)))


def test_the_regime_is_persistent_and_both_regimes_appear():
    s = RegimeSyntheticSettings(n_coins=2, n_bars=40_000, seed=3)           # only the chain is drawn: cheap
    path = regime_path(s)
    assert set(path) == {0, 1}
    runs = np.diff(np.flatnonzero(np.diff(path) != 0))
    stay_block = 0.5 * (1 + (2 * s.stay_prob - 1) ** s.horizon)             # two states: P(same after horizon bars)
    expected = 1.0 / (1.0 - stay_block)                                     # mean run length in blocks, ~25.5
    assert runs.mean() == pytest.approx(expected, rel=0.2)
    # in the dataset the true regime is constant per timestamp (shared by all coins) and both regimes are present
    e = build_regime_synthetic(RegimeSyntheticSettings(n_coins=3, n_bars=1200, seed=3))
    rid = e[f"{ORACLE_PREFIX}regime_id"].reshape(3, -1)
    assert (rid == rid[:1]).all() and set(np.unique(rid)) == {0, 1}


def test_the_regime_is_observable_from_the_market_channel_of_the_window(e5):
    s = DEFAULT
    close_moves = np.asarray(e5["X_4h"], np.float64)[:, :, 2].reshape(s.n_coins, -1, s.window)
    market = close_moves.mean(axis=0)                       # (timestamps, window): the coins' average ~ the market
    realised = np.sqrt((market[:, -8:] ** 2).mean(axis=1))   # realised market volatility, trailing 8 bars
    true = e5[f"{ORACLE_PREFIX}regime_id"].reshape(s.n_coins, -1)[0]
    threshold = s.market_sigma * np.sqrt(s.market_vol_by_regime[0] * s.market_vol_by_regime[1])   # geometric middle
    accuracy = float(((realised > threshold).astype(int) == true).mean())
    assert accuracy > 0.8, accuracy
    assert set(e5["synthetic"]["regime"]) == {"0", "1", "pooled"}
    vol = [e5["synthetic"]["regime"][k]["market_vol"] for k in ("0", "1")]
    assert vol[1] > 1.8 * vol[0]


def test_the_planted_signal_is_invisible_pooled_and_strong_inside_each_regime(e5):
    f1, f2 = (np.asarray(e5[f"{ORACLE_PREFIX}{k}"], np.float64) for k in ("f1", "f2"))
    rid = np.asarray(e5[f"{ORACLE_PREFIX}regime_id"])
    y = np.asarray(e5["y_close_reg"], np.float64)
    oracle = metrics.rank_ic(y, np.asarray(e5[oracle_keys("close")[0]], np.float64), _ts(e5))
    pooled, _ = _rank_ic_of_fit(e5, [f1, f2])
    inter, _ = _rank_ic_of_fit(e5, [f1 * (rid == 0), f1 * (rid == 1), f2 * (rid == 0), f2 * (rid == 1)])
    share_gap = abs(float((rid == 0).mean()) - float((rid == 1).mean()))
    print(f"E5 default: pooled IC {pooled:.4f}, regime-interaction IC {inter:.4f}, oracle IC {oracle:.4f}")
    # the pooled fit's ranking is +-IC(f1) in the two regimes, so its mean is IC(f1) x (share gap); the bound is that
    # plus 0.01 of sampling noise, and below the 0.02 of the spec on this seed
    assert abs(pooled) < min(0.02, 1.2 * share_gap * oracle + 0.01)
    assert oracle > 0.08 and inter >= 0.7 * oracle
    assert e5["synthetic"]["regime"]["pooled"]["oracle_rank_ic"] == pytest.approx(oracle)
    for k in ("0", "1"):
        assert e5["synthetic"]["regime"][k]["oracle_rank_ic"] > 0.08                   # strong in each regime


def test_equal_signal_in_every_regime_reduces_to_the_e4_behaviour():
    s = RegimeSyntheticSettings(n_coins=24, n_bars=2400, seed=1, signal_by_regime=((1.0, 0.0), (1.0, 0.0)))
    e = build_regime_synthetic(s)
    y = np.asarray(e["y_close_reg"], np.float64)
    oracle = metrics.rank_ic(y, np.asarray(e[oracle_keys("close")[0]], np.float64), _ts(e))
    pooled, _ = _rank_ic_of_fit(e, [np.asarray(e[f"{ORACLE_PREFIX}f1"], np.float64)])
    assert oracle > 0.08 and pooled >= 0.9 * oracle


def test_e5_is_a_contract_artifact_the_loader_reads(e5, tmp_path):
    write_artifact(e5, tmp_path / "e5.dataset", source_commit=SHA)
    ds = load_dataset(LoaderSettings(directory=str(tmp_path), name="e5.dataset", local_dir="")).dataset
    run_common.check_decode(ds, run_common.price_targets(ds))
    assert ds["environment"]["name"] == "E5" and ds["synthetic"]["generator"].endswith("synthetic_regime")
    assert np.array_equal(ds[f"{ORACLE_PREFIX}regime_id"], e5[f"{ORACLE_PREFIX}regime_id"])
    assert ds["synthetic"]["regime"]["pooled"]["rows"] == len(ds["last_candles"])


def test_the_cli_writes_e5_and_refuses_unknown_settings(tmp_path):
    out = tmp_path / "e5"
    assert envs_main(["e5", str(out), "--settings", json.dumps({"n_coins": 3, "n_bars": 200, "stay_prob": 0.9,
                                                                "signal_by_regime": [[1, 0], [0, 1]]})]) == 0
    with pytest.raises(ValueError, match="unknown key"):
        envs_main(["e5", str(tmp_path / "bad"), "--settings", '{"n_regime": 2}'])


def test_settings_refuse_what_cannot_be_simulated():
    for bad in ({"n_regimes": 1}, {"stay_prob": 1.0}, {"stay_prob": 0.0}, {"market_vol_by_regime": (1.0,)},
                {"market_vol_by_regime": (1.0, -1.0)}, {"signal_by_regime": ((1.0, 0.0),)},
                {"signal_by_regime": ((1.0,), (1.0, 0.0))}, {"window": 4, "signal_bars": 3}, {"n_coins": 1}):
        with pytest.raises(ValueError):
            RegimeSyntheticSettings(**bad)
    s = from_dict(RegimeSyntheticSettings, {"n_regimes": 3, "market_vol_by_regime": [1, 2, 3],
                                            "signal_by_regime": [[1, 0], [0, 1], [-1, 0]]})
    assert s.market_vol_by_regime == (1.0, 2.0, 3.0) and s.signal_by_regime[2] == (-1.0, 0.0)


def test_e4_output_is_unchanged_after_the_refactor_that_e5_shares():
    """Byte identity where the platform's float library matches the one the digest was measured on; elsewhere (CI:
    another CPU / Python, whose exp / log differ in the last bit) the per-array sums agree to 1e-6."""
    e = build_panel_synthetic(PanelSyntheticSettings(n_coins=6, n_bars=400, seed=1))
    if _digest(e) == E4_DIGEST:
        return
    ref = json.loads((Path(__file__).parents[1] / "fixtures" / "e4_fingerprint.json").read_text())["arrays"]
    arrays = {k: v for k, v in e.items() if isinstance(v, np.ndarray)}
    assert sorted(arrays) == sorted(ref)
    for k, v in arrays.items():
        r = ref[k]
        assert list(v.shape) == r["shape"] and str(v.dtype) == r["dtype"], k
        got = (np.sum(v, dtype=np.float64), np.sum(np.abs(v), dtype=np.float64), np.sum(np.square(v, dtype=np.float64)))
        assert got == pytest.approx((r["sum"], r["abs_sum"], r["sq_sum"]), rel=1e-6, abs=1e-9), k
