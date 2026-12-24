"""Round MARKETTIME: the exposure uses the past only, and the target keeps the market's move."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "lab" / "xs"))
import xs_time as T  # noqa: E402
import xs_time_read as TR  # noqa: E402


def test_place_is_the_share_of_past_days_below_today():
    got = TR.place(np.array([1.0, 2.0, 3.0, 4.0, np.nan]), np.array([0.0, 2.5, 9.0, np.nan]))
    assert got.tolist() == [0.0, 0.5, 1.0, 0.0]


def test_a_day_of_exposure_does_not_change_when_later_days_do():
    days = pd.date_range("2021-01-01", "2023-01-31")
    a = np.random.default_rng(0).normal(size=len(days))
    b, cut = a.copy(), days.get_loc("2022-08-15")
    b[cut + 1:] += 5
    ea, eb = (TR.exposure(lambda q, k, v=v: v[k], days) for v in (a, b))
    assert ea.iloc[:cut + 1].equals(eb.iloc[:cut + 1]) and not ea.equals(eb)
    assert (ea.loc[:"2022-06-30"] == 0).all() and ea.loc["2022-07-05":"2022-08-15"].between(0, 1).all()


def test_target_keeps_the_market_and_reads_volatility_from_the_past():
    days = pd.date_range("2022-01-01", periods=120)
    c = pd.DataFrame(np.exp(np.random.default_rng(1).normal(0, 0.03, (120, 5)).cumsum(axis=0)), days)
    y = pd.DataFrame(0.05, days, c.columns)                        # every coin rises: a market move
    t = T.target({"c": c}, y)
    assert np.isnan(t[:39]).all() and (t[60:] > 0).all()
    later = c.copy()
    later.iloc[90:] *= 3
    assert np.array_equal(T.target({"c": later}, y)[:90], t[:90], equal_nan=True)
