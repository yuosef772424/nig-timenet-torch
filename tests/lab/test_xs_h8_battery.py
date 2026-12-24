"""The 8 h battery: the net at any fee from one run of the book, and the risk that is computed once."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_h8 as H  # noqa: E402
import xs_h8_battery as Z  # noqa: E402


def market(rows: int = 900, coins: int = 60) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rng, i = np.random.default_rng(0), pd.date_range("2023-01-01", periods=rows, freq="8h")
    c = pd.DataFrame(np.exp(rng.normal(0, 0.02, (rows, coins)).cumsum(axis=0)), i, [f"C{k}" for k in range(coins)])
    m = {"c": c, "px": c, "fund": pd.DataFrame(1e-4, i, c.columns)}
    return m, c.notna(), pd.DataFrame(rng.normal(size=c.shape), i, c.columns)


def test_net_at_any_fee_is_the_book_at_that_fee():
    m, uni, s = market()
    w = B.weights(s, m, uni, hold=1, window=H.WINDOW)
    p = Z.parts(w, m)
    for fee in (0.0, 0.0008, 0.003):
        want = H.daily(B.pnl(w, m, fee))["net"].loc[Z.T.BOTH]
        assert np.allclose(Z.net(p, fee), want)
    assert (Z.net(p, 0.0) >= Z.net(p, 0.0008)).all()


def test_risk_computed_once_gives_the_same_book():
    m, uni, s = market()
    for o in ({"hold": 1}, {"hold": 1, "stay": 0.3}, {"hold": 3, "share": 0.2}):
        a = B.weights(s, m, uni, window=H.WINDOW, **o)
        b = B.weights(s, m, uni, window=H.WINDOW, known=B.risk(m, uni, H.WINDOW), **o)
        pd.testing.assert_frame_equal(a, b)


def test_rules_use_only_what_was_known():
    m, _, _ = market()
    cut = {k: v.iloc[:700] for k, v in m.items()}
    m["fund"].iloc[699] = 9.0                                      # paid after the decision of the last row
    for k, v in Z.rules(m).items():
        assert np.allclose(v.iloc[699], Z.rules(cut)[k].iloc[699], equal_nan=True), k
