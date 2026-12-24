"""lab/xs battery v2: its own arithmetic on made-up books whose answer is known."""
import sys

import numpy as np
import pandas as pd
import pytest

from tests.scan import ROOT

pytest.importorskip("scipy")
sys.path.insert(0, str(ROOT / "lab" / "xs"))
import xs_battery as T  # noqa: E402
import xs_classic as C  # noqa: E402

DAYS = pd.date_range("2022-07-01", "2026-06-29", freq="D")


def series(mean, sd, seed=0):
    return pd.Series(np.random.default_rng(seed).normal(mean, sd, len(DAYS)), DAYS)


def test_the_fall_counts_a_loss_from_the_first_day():
    f = T.fall(pd.Series([-0.10, 0.0, 0.25, -0.20]))
    assert f.round(4).tolist() == [-0.10, -0.10, 0.0, -0.20]


def test_a_useless_signal_fails_the_deflated_sharpe_and_a_strong_one_passes():
    assert T.deflated_sharpe(series(0.0, 0.007).to_numpy(), 0.03, 60) < 0.5
    assert T.deflated_sharpe(series(0.0015, 0.007).to_numpy(), 0.03, 60) > 0.99
    x = series(0.0005, 0.007).to_numpy()
    assert T.deflated_sharpe(x, 0.03, 200) < T.deflated_sharpe(x, 0.03, 10)         # more trials, less belief


def test_a_book_made_of_the_references_leaves_nothing_over():
    refs = pd.DataFrame({"a": series(0.001, 0.01, 1), "b": series(-0.001, 0.01, 2)})
    noise = series(0.0, 0.002, 3)
    copy = T.left_over(0.5 * refs["a"] - 0.3 * refs["b"] + noise - noise.mean(), refs)
    assert copy["lo"] < 0 < copy["hi"] and copy["loadings"]["a"] == pytest.approx(0.5, abs=0.02)
    own = T.left_over(0.5 * refs["a"] + noise - noise.mean() + 0.001, refs)
    assert own["lo"] > 0 and own["alpha"] == pytest.approx(0.1, abs=0.005)


def test_paired_sees_a_constant_gap_and_the_verdict_counts():
    a = series(0, 0.01)
    assert T.paired(a + 0.001, a) == pytest.approx([0.1, 0.1, 0.1])
    got = [T.judge({i: i >= bad for i in range(15)}) for bad in (0, 1, 3, 4)]
    assert got == ["SOLID", "PROMISING", "PROMISING", "WEAK"]


@pytest.fixture(scope="module")
def market():
    rng, coins = np.random.default_rng(0), [f"C{i:02d}" for i in range(60)]
    days = pd.date_range("2022-03-01", "2026-06-30", freq="D")
    r = rng.normal(0, 0.03, (len(days), 60)) + rng.normal(0, 0.02, (len(days), 1))
    c = pd.DataFrame(100 * np.exp(r.cumsum(axis=0)), days, coins)
    m = {"c": c, "px": c, "qv": c * 1e6, "fund": pd.DataFrame(0.0, days, coins)}
    return m, c.notna()


def test_trades_and_order_of_a_signal_that_knows_the_answer(market):
    m, uni = market
    T.G.update(m=m, uni=uni)
    truth = m["px"].shift(-5) / m["px"] - 1
    good, bad = T.trades(truth), T.trades(-truth)
    assert good["long"]["hit"] == 1 and good["short"]["hit"] == 1 and good["all"]["loss"] != good["all"]["loss"]
    assert bad["all"]["hit"] == 0 and bad["all"]["mean"] == pytest.approx(-good["all"]["mean"] - 4 * T.B.COST * 100)
    o = T.order(truth)
    assert o["ic"][5][0] == pytest.approx(1.0) and list(o["deciles"]) == list(range(1, 11))
    assert o["deciles"][10][0] > 0 > o["deciles"][1][0]


def test_the_classic_table_keeps_val_before_test_and_the_slope_positive(market):
    m, uni = market
    val, test = C.table(m["px"].shift(-5) / m["px"] - 1, m, uni)
    assert val["end_time"].max() + pd.Timedelta(days=5) < test["end_time"].min()
    assert ((test["p_dir"] > 0.5) == (test["mu"] > 0)).all() and not test.isna().any().any()
    assert np.corrcoef(test["mu"], test["y_ret"])[0, 1] > 0.9
