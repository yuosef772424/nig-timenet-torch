"""lab/xs/xs_h8.py: what a row knows, what it is traded at, and which funding it pays."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_h8 as H  # noqa: E402
import xs_run as R  # noqa: E402
import xs_timing as T  # noqa: E402

COINS = ("AUSDT", "BUSDT", "CUSDT")


def _root(tmp: Path, change=None) -> Path:
    rng, n = np.random.default_rng(0), 6 * 200
    t = pd.date_range("2025-01-01", periods=n, freq="4h")
    for d in ("raw4h", "fund"):
        (tmp / d).mkdir(parents=True)
    for c in COINS:
        px = 100 * np.exp(rng.normal(0, 0.02, n + 1).cumsum())
        o, cl = px[:-1], px[1:]
        f = pd.DataFrame({"t": t.astype("datetime64[ms]").astype("int64"), "o": o, "h": np.maximum(o, cl) * 1.01,
                          "l": np.minimum(o, cl) * 0.99, "c": cl, "qv": rng.uniform(5e6, 9e6, n), "n": 10, "tbq": 1e6})
        if change is not None:
            f.loc[f.index[t >= change], ["o", "h", "l", "c", "qv"]] *= 1.7
        f.to_parquet(tmp / "raw4h" / f"{c}.parquet")
        k = t[t.hour % 8 == 0]
        paid = pd.DataFrame({"calc_time": k.astype("datetime64[ms]").astype("int64") + 3,
                             "last_funding_rate": np.arange(len(k)) * 1.0})
        paid.to_parquet(tmp / "fund" / f"{c}.parquet")
    return tmp


def test_a_row_knows_nothing_that_starts_at_or_after_it(tmp_path):
    t = pd.Timestamp("2025-06-10 08:00")
    a, b = (H.prepare(str(_root(tmp_path / k, c))) for k, c in (("a", None), ("b", t)))
    i = a[4].index.get_loc(t)
    assert np.array_equal(a[3][:i + 1], b[3][:i + 1], equal_nan=True) and np.isfinite(a[3][i]).any()
    assert not np.array_equal(a[3][i + 1], b[3][i + 1], equal_nan=True)
    assert a[1].iloc[:i + 1].equals(b[1].iloc[:i + 1])


@pytest.mark.parametrize("late", [False, True])
def test_price_label_and_funding_of_a_row(tmp_path, late):
    root = _root(tmp_path)
    m, uni, _, _, y = H.prepare(str(root), late)
    d = pd.read_parquet(root / "raw4h" / "AUSDT.parquet")
    o = pd.Series(d["o"].to_numpy(), pd.to_datetime(d["t"], unit="ms"))
    t, lag = pd.Timestamp("2025-06-10 08:00"), pd.Timedelta(hours=4 if late else 0)
    assert uni.loc[t, "AUSDT"]
    assert m["px"].loc[t, "AUSDT"] == o[t + lag]
    assert y.loc[t, "AUSDT"] == pytest.approx(o[t + lag + H.STEP] / o[t + lag] - 1)
    k = int((t + H.STEP - pd.Timestamp("2025-01-01")) / H.STEP)    # the payment at t + 8 h, not the one at t
    assert m["fund"].loc[t, "AUSDT"] == k


def test_the_folds_leave_a_week_between_training_and_test():
    index = pd.date_range("2020-01-01", "2023-01-01", freq="8h", inclusive="left")
    for _, tr, va, te in R.folds(index):
        assert min(index[te][0] - index[va][-1], index[va][0] - index[tr][-1]) > pd.Timedelta(days=6)
        assert te.sum() % 3 == 0


def test_a_trade_waits_while_the_forecast_is_against_it_and_not_longer_than_a_day():
    want = np.array([[0.1, -0.1, 0.1]] * 5)
    score = np.array([[0.2, 0.2, np.nan]] * 5)                     # against the buy, for the sale, unknown
    held, share = T.timed(want, score)
    assert held[:, 0].tolist() == [0, 0, 0, 0.1, 0.1] and (held[:, 1] == -0.1).all() and (held[:, 2] == 0.1).all()
    assert share == pytest.approx(1 / 3)
    held, _ = T.timed(want, np.array([[0.2] * 3, [0.8] * 3, [0.2] * 3, [0.2] * 3, [0.2] * 3]))
    assert held[:, 0].tolist() == [0, 0.1, 0.1, 0.1, 0.1] and held[0, 1] == -0.1


def test_no_opinion_gives_the_wanted_book():
    want = np.random.default_rng(0).normal(size=(30, 7))
    held, share = T.timed(want, np.full((30, 7), np.nan))
    assert np.array_equal(held, want) and share == 0


def test_a_held_coin_stays_until_it_leaves_the_wide_band():
    n, rng = 60, np.random.default_rng(3)
    t, co = pd.date_range("2025-01-01", periods=200, freq="8h"), [f"C{i:02d}" for i in range(n)]
    c = pd.DataFrame(np.exp(rng.normal(0, 0.02, (200, n)).cumsum(axis=0)), t, co)
    uni, m = pd.DataFrame(True, t, co), {"c": c}
    s = pd.DataFrame(np.tile(np.arange(n, dtype=float), (200, 1)), t, co)
    s.iloc[151:, 59], s.iloc[161:, 58] = 47.5, 10.5                # 59 falls to the best fifth, 58 out of the third
    a, b = (B.weights(s, m, uni, hold=1, window=60, stay=k) > 0 for k in (0.0, 0.3))
    assert a.iloc[150].equals(b.iloc[150]) and a.iloc[150].sum() == 6 == b.iloc[170].sum()
    assert not a.iloc[155]["C59"] and b.iloc[155]["C59"] and b.iloc[170]["C59"]
    assert b.iloc[155]["C58"] and not b.iloc[170]["C58"] and b.iloc[170]["C53"]
    short = B.weights(s, m, uni, hold=1, window=60, stay=0.3) < 0
    assert set(np.flatnonzero(short.iloc[150])) == set(range(6))
