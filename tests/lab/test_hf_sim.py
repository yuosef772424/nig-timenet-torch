"""lab/hf: the execution is resolved against the trader, and the features read nothing after the decision."""
import sys

import numpy as np
import pandas as pd
import pytest

from tests.scan import ROOT

sys.path.insert(0, str(ROOT / "lab" / "hf"))
import hf_audit as A  # noqa: E402
import hf_data as D  # noqa: E402
import hf_run as R  # noqa: E402
import hf_sim as X  # noqa: E402

FREE = X.Exec(maker=0, taker=0, slip=0, stop_sigma=3.0)


def _grid(o, h, lo, c):
    return {k: np.asarray(v, float)[:, None] for k, v in {"o": o, "h": h, "l": lo, "c": c}.items()}


def _run(g, side=1, bars=2, ex=FREE, sigma=0.01):
    r = X.simulate(g, np.array([1]), np.array([0]), np.array([side]), np.array([sigma]), bars, ex)
    return {k: v[0] for k, v in r.items()}


def _flat(n=10):
    return [100.0] * n


def test_a_touch_does_not_fill_a_limit():
    g = _grid(_flat(), [101.0] * 10, _flat(), _flat())
    r = _run(g)
    assert not r["filled"] and r["net"] == 0.0


def test_a_trade_through_fills_and_the_time_exit_is_a_limit():
    g = _grid(_flat(), [101.0] * 10, [99.0] * 10, _flat())
    r = _run(g)
    assert r["filled"] and r["kind"] == 0 and r["gross"] == 0.0


def test_the_stop_wins_when_one_candle_holds_both_stop_and_target():
    g = _grid(_flat(), [100, 100, 120, 100, 100, 100, 100, 100, 100, 100],
              [99, 99, 80, 99, 99, 99, 99, 99, 99, 99], _flat())
    r = _run(g, ex=X.Exec(maker=0, taker=0, slip=0, target_sigma=1.0))
    assert r["kind"] == 2 and r["gross"] == pytest.approx(-3 * 0.01 * np.sqrt(2))


@pytest.mark.parametrize("side", [1, -1])
def test_a_gap_through_the_stop_pays_the_open_not_the_stop(side):
    level = 100 - side * 20
    o = [100, 100, level, level, level, level, level, level]
    g = _grid(o, [max(x, 100) + 1 for x in o], [min(x, 100) - 1 for x in o], o)
    r = _run(g, side)
    assert r["kind"] == 2 and r["gross"] == pytest.approx(-0.20)


def test_fees_are_charged_on_both_sides():
    g = _grid(_flat(), [101.0] * 10, [99.0] * 10, _flat())
    assert _run(g, ex=X.Exec())["net"] == pytest.approx(-0.0004)


def _market(n=2600, coins=6, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, (n, coins)), axis=0))
    o = np.vstack([c[:1], c[:-1]])
    up, dn = np.exp(np.abs(rng.normal(0, 0.001, (2, n, coins))))
    qv = rng.lognormal(10, 1, (n, coins))
    g = {"o": o, "h": np.maximum(o, c) * up, "l": np.minimum(o, c) / dn, "c": c, "qv": qv,
         "tbq": qv * rng.uniform(0.2, 0.8, (n, coins)), "n": rng.integers(10, 1000, (n, coins)).astype(float)}
    return pd.date_range("2024-01-01", periods=n, freq="5min"), g


def test_the_auditor_passes_the_real_features_and_catches_a_future_candle():
    times, g = _market()
    assert A.causal(times, g, A.hf_features) == (True, 0.0)
    ok, gap = A.causal(times, g, lambda t, g, at: np.log(g["c"][at] / g["o"][at]))
    assert not ok and gap > 0


def test_equal_infinities_are_no_leak_but_a_value_turned_infinite_is():
    times, g = _market()
    assert A.causal(times, g, lambda t, g, at: np.array([-np.inf, np.nan, 1.0])) == (True, 0.0)
    ok, gap = A.causal(times, g, lambda t, g, at: np.where(g["c"][at] > g["o"][at], np.inf, 0.0))
    assert not ok and gap > 1e300


def test_the_label_skips_the_first_candle_after_the_decision():
    _, g = _market()
    at = np.array([2100])
    sigma = np.full((1, 6), 0.002)
    a = D.label(g, at, sigma, 12)
    b = {k: v.copy() for k, v in g.items()}
    b["o"][2100] *= 1.05                                            # the price at the decision itself
    b["c"][2099] *= 1.05
    assert np.array_equal(a, D.label(b, at, sigma, 12))


def test_the_cap_does_not_choose_among_orders_known_to_fill():
    d = pd.DataFrame({"i": [10, 10, 10, 22, 22], "j": [0, 1, 2, 3, 4], "side": [1, 1, 1, 1, -1],
                      "s": [3., 2., 1., 1., 1.],
                      "exit": [58, 58, 58, 70, 70], "filled": [False, True, True, True, True]})
    assert R.capped(d, 1)["j"].tolist() == [3, 4]        # coin 0 did not fill; coins 1 and 2 were never sent
    assert R.capped(d, 2)["j"].tolist() == [1, 3, 4]
