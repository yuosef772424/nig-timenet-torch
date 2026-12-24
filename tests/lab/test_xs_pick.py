"""The third paper book: a target fills at its price, costs and funding stop with the exit, the future stays unknown."""
import sys

import numpy as np

from tests.scan import ROOT

sys.path.insert(0, str(ROOT / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_pick as K  # noqa: E402


def trade(side, high=100.0, low=100.0, level=None, marks=(101, 102, 103, 104, 105), bar=8):
    h, lo = np.full((1, K.BARS), 100.0), np.full((1, K.BARS), 100.0)
    h[0, bar], lo[0, bar] = high, low
    return K.day_returns(np.array([side]), np.array([100.0]), h, lo, np.array([marks], float), np.full((1, 5), 0.001),
                         None if level is None else np.array([level], float))


def test_a_held_trade_adds_up_to_the_price_change_less_cost_and_funding():
    r, at = trade(1.0)
    assert at[0] == K.BARS and np.isclose(r.sum(), 0.05 - 5 * 0.001 - 2 * B.COST)
    assert np.isclose(trade(-1.0)[0].sum(), -0.05 + 5 * 0.001 - 2 * B.COST)


def test_a_target_ends_the_trade_at_its_price_on_the_day_it_is_reached():
    r, at = trade(1.0, high=109.0, level=108.0)
    assert at[0] == 8 and np.isclose(r.sum(), 0.08 - 2 * 0.001 - 2 * B.COST) and not r[0, 2:].any()
    r, _ = trade(-1.0, low=91.0, level=92.0)
    assert np.isclose(r.sum(), 0.08 + 2 * 0.001 - 2 * B.COST)
    assert trade(1.0, high=107.9, level=108.0)[1][0] == K.BARS


def test_days_that_have_not_come_stay_unknown():
    r, _ = trade(1.0, level=108.0, marks=(101, 102, np.nan, np.nan, np.nan))
    assert np.isfinite(r[0, :2]).all() and np.isnan(r[0, 2:]).all()
