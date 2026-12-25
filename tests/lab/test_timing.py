"""lab/timing: no input, weight, signal or guard sees past the decision, and the account counts money right."""

import sys

import numpy as np
import pandas as pd
import pytest

from tests.scan import ROOT

sys.path.insert(0, str(ROOT / "lab" / "timing"))
import tm_book as B  # noqa: E402
import tm_data as D  # noqa: E402


@pytest.fixture(scope="module")
def market():
    rng, n = np.random.default_rng(0), 1500
    coins = ["BTCUSDT", "ETHUSDT", *(f"C{i}USDT" for i in range(12))]
    t = pd.date_range("2023-01-01", periods=n, freq="4h")
    c = pd.DataFrame(100 * np.exp((rng.normal(0, 0.01, (n, 1)) + rng.normal(0, 0.01, (n, 14))).cumsum(0)), t, coins)
    px, up = c * (1 + rng.normal(0, 1e-3, c.shape)), 1 + rng.uniform(0, 0.01, c.shape)
    qv = pd.DataFrame(rng.lognormal(17, 0.5, c.shape), t, coins)
    return {
        "c": c,
        "px": px,
        "o": c.shift().bfill(),
        "h": c * up,
        "l": c / up,
        "qv": qv,
        "tbq": qv * rng.uniform(0.4, 0.6, c.shape),
        "n": qv,
        "fund": pd.DataFrame(1e-4, t, coins).where(np.repeat(t.hour.to_numpy()[:, None] % 8 == 0, 14, axis=1)),
    }


def test_nothing_known_at_the_decision_comes_from_later_candles(market):
    cut = market["c"].index[1100]
    late = {
        k: v.mul(np.where(v.index <= (cut + D.BAR if k == "px" else cut), 1.0, 1.7), axis=0) for k, v in market.items()
    }
    a, b = D.build("", m=market), D.build("", m=late)
    old = a["x"].index <= cut
    pd.testing.assert_frame_equal(a["x"][old], b["x"][old])
    pd.testing.assert_frame_equal(a["w"][old], b["w"][old])
    assert np.array_equal(a["seq"][old], b["seq"][old]) and (a["w"].sum(axis=1).iloc[-1] == pytest.approx(1))
    assert not np.allclose(a["x"][~old].fillna(0), b["x"][~old].fillna(0))


def test_label_starts_at_the_traded_price(market):
    d = D.build("", m=market)
    i = 1200
    w, px = d["w"].iloc[i], market["px"]
    one = (w * (px.iloc[i + 1] / px.iloc[i] - 1)).sum()
    assert d["mkt"].iloc[i] == pytest.approx(one)
    want = np.log1p(d["mkt"].iloc[i : i + 2]).sum() / (d["vol"].iloc[i] * 2**0.5)
    assert d["y"][2].iloc[i] == pytest.approx(want)


def test_account_by_hand():
    t = pd.date_range("2024-01-01", periods=4, freq="4h")
    d = {
        "w": pd.DataFrame(0.5, t, ["A", "B"]),
        "ret": pd.DataFrame({"A": [0.1, 0, 0, 0], "B": [-0.1, 0.1, 0, 0]}, t),
        "fund": pd.DataFrame({"A": [0.01, 0, 0, 0], "B": 0.0}, t),
    }
    a = B.account(pd.Series([1.0, 1, 0, 0], t), d)
    assert np.allclose(a["fee"], [-0.0008, -0.00008, -0.0008, 0])  # buy all, back to equal weights, sell all
    assert np.allclose(a["gross"], [0, 0.05, 0, 0]) and np.allclose(a["fund"], [-0.005, 0, 0, 0])
    assert B.trades(pd.Series([1.0, 1, 0, 0], t), d).tolist() == pytest.approx([a["net"].sum()])


def test_signal_and_guard_use_the_past_only(market):
    d = D.build("", m=market)
    score = pd.Series(np.random.default_rng(1).normal(size=1500), d["x"].index)
    s = B.signal(score, 0.2)
    changed = score.copy()
    changed.iloc[1300:] += 5
    pd.testing.assert_series_equal(s.iloc[:1300], B.signal(changed, 0.2).iloc[:1300])
    g = B.guard(s, 2, d, look=30)
    late = {**d, "ret": d["ret"].sub(np.where(d["ret"].index < d["x"].index[1300], 0.0, 0.02), axis=0)}
    pd.testing.assert_series_equal(g.iloc[:1301], B.guard(s, 2, late, look=30).iloc[:1301])
    assert (g.fillna(0) <= s.fillna(0)).all() and 0 < g.sum() < s.sum() and g.isna().sum() == s.isna().sum()
