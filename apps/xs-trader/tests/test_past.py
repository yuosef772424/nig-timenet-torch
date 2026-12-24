"""Past days: what was not known then is not used, and every trade is counted once. ``python -m pytest tests/test_past.py``."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from test_desk import real  # noqa: E402, F401

from app import desk as D  # noqa: E402
from app import past as P  # noqa: E402
from app.candles import BAR, DAY, KEEP, Candles  # noqa: E402
from app.exchange import Refused  # noqa: E402
from app.sizing import choose  # noqa: E402

T = P.ms("2026-08-03") + BAR
NONE = (np.empty(0), np.empty(0))
RULE = {"live": True, "tick": "0.01", "step": "0.001", "min_qty": 0.001, "max_qty": 1e6, "min_usdt": 5}
SET = {k: v[0] for k, v in D.SETTINGS.items()}


def flat(n=60, price=100.0):
    t = T - 12 * BAR + np.arange(n) * BAR
    return np.c_[t, np.full((n, 4), price), np.ones(n)].astype(float)


def test_the_target_is_taken_when_touched_and_nothing_after_it_counts():
    r = flat()
    r[20, 2], r[25, 1:5] = 116, 10                                 # candle 8 of the trade touches 115; later the price falls
    x = P.outcome(r, NONE, 1, 5.0, T, T + 9 * DAY)
    assert (x["reason"], x["exit"], x["closed"]) == ("target", 115, T + 9 * BAR)
    assert x["net"] == pytest.approx(0.15 - 0.0016) and x["marks"][-1] == [x["closed"], x["net"]]
    assert P.outcome(r, NONE, -1, 5.0, T, T + 9 * DAY)["reason"] == "target"


def test_time_exit_open_trade_stopped_coin_and_a_coin_without_a_price():
    r = flat()
    r[42, 1:5] = 90                                                # the first candle after five days
    x = P.outcome(r, NONE, -1, 50.0, T, T + 6 * DAY)
    assert x["reason"] == "time" and x["closed"] == T + 5 * DAY and x["net"] == pytest.approx(0.10 - 0.0016)
    assert P.outcome(r[:20], NONE, 1, 50.0, T, T + 8 * BAR)["reason"] == "open"
    assert P.outcome(r[:20], NONE, 1, 50.0, T, T + 6 * DAY)["exit"] == 100    # it stopped trading: its last price
    assert P.outcome(r[13:], NONE, 1, 5.0, T, T + 6 * DAY) is None


def test_funding_is_paid_while_the_trade_is_open_only():
    fees = np.array([T, T + 8 * 3600_000, T + 5 * DAY, T + 5 * DAY + 1]), np.array([.5, .001, .002, .5])
    assert P.outcome(flat(), fees, 1, 50.0, T, T + 6 * DAY)["net"] == pytest.approx(-0.0016 - 0.003)
    assert P.outcome(flat(), fees, -1, 50.0, T, T + 6 * DAY)["net"] == pytest.approx(-0.0016 + 0.003)


def test_the_days_add_up_and_the_desk_rules_hold():
    coins = [f"C{i}USDT" for i in range(8)]
    box = {c: flat(90) for c in coins}
    box["C0USDT"][24:, 1:5] = 110                                  # from the second day on
    days = [{"day": P.name(T + d * DAY), "coins": [{"coin": c, "score": .5, "risk": 0, "atr": 20.0, "close": 100.0,
                                                    "weight": (.25 if i < 4 else -.25) * (-1 if d == 1 and i == 0 else 1)}
                                                   for i, c in enumerate(coins)]} for d in range(2)]
    out = P.replay(days, box, [], dict.fromkeys(coins, RULE), SET | {"capital": 1000, "max_trade_pct": 10}, T + 7 * DAY)
    first = [x for x in out["trades"] if x["day"] == days[0]["day"]]
    assert all(x["usdt"] == pytest.approx(50) for x in first)
    assert "المعاكس" in next(x["why"] for x in out["trades"] if x["day"] == days[1]["day"] and x["coin"] == "C0USDT")
    assert out["net"] == pytest.approx(sum(x["usdt"] * x["net"] for x in out["trades"])) == pytest.approx(out["curve"][-1][1], abs=1e-3)
    assert out["net"] == pytest.approx(out["buy"] + out["sell"]) and out["won"] == 1 and out["entered"] == out["closed"] == 15
    small = P.replay(days, box, [], dict.fromkeys(coins, RULE), SET | {"capital": 60}, T + 7 * DAY)
    got = [x["usdt"] for x in small["trades"] if x["usdt"]]
    assert got and max(got) < 5.3 and sum(x["usdt"] for x in small["trades"] if x["day"] == days[0]["day"]) <= 36


def test_buys_only_takes_the_stronger_half_of_the_buys_in_equal_amounts():
    coins = [{"coin": f"C{i}USDT", "score": 1 - i / 10, "weight": w, "risk": 0, "atr": 20.0, "close": 100.0}
             for i, w in enumerate((.1, .4, .2, .2, .1, -.5, -.5))]
    got = {r["coin"]: r["weight"] for r in choose(coins, "buy5") if r["weight"]}
    assert got == {"C0USDT": .5, "C1USDT": .5} and choose(coins, "both") is coins
    box = {r["coin"]: flat(90) for r in coins}
    days = [{"day": P.name(T), "coins": coins}]
    out = P.replay(days, box, [], dict.fromkeys(box, RULE), SET | {"capital": 1000, "max_trade_pct": 10, "strategy": "buy5"}, T + 7 * DAY)
    assert [x["usdt"] for x in out["trades"]] == [100, 100] and out["sell"] == 0
    low = P.replay(days, box, [], dict.fromkeys(box, RULE), SET | {"capital": 40, "strategy": "buy5"}, T + 7 * DAY)
    assert sum(x["usdt"] for x in low["trades"]) <= 40 / 5         # never more than the capital, whatever ``small_gross`` says


def test_the_strategy_changes_the_offer_and_not_the_signal(real):  # noqa: F811
    desk, _ = real
    desk.set({"strategy": "buy5"})
    assert {r["coin"] for r in desk.offered()["coins"] if r["weight"]} == {"C0USDT"}
    assert sum(r["weight"] != 0 for r in desk.signal()["coins"]) == 6
    with pytest.raises(ValueError):
        desk.plan(["C7USDT"])
    with pytest.raises(ValueError):
        desk.set({"strategy": "x"})
    assert D.Desk().settings["strategy"] == "buy5"


class Market:
    """Coins: one old, one listed lately, one that stopped, one only announced."""

    def __init__(self, end):
        self.end, self.asked, self.cut = end, [], 0
        self.span = {"OLDUSDT": (0, end), "NEWUSDT": (end - 30 * DAY, end), "GONEUSDT": (0, end - 20 * DAY)}

    def rules(self, every=False):
        r = {"OLDUSDT": True, "NEWUSDT": True} | ({"GONEUSDT": False, "SOONUSDT": False} if every else {})
        return {c: RULE | {"live": v} for c, v in r.items()}

    def get(self, path, symbol, interval, startTime, endTime, limit):
        self.asked.append(symbol)
        if symbol == "SOONUSDT":
            raise Refused(-1122, "Invalid symbol status.")
        if self.cut and len(self.asked) >= self.cut:
            raise Refused(-1003, "Too many requests")
        a, b = self.span[symbol]
        t = range(max(startTime, a), min(endTime + 1, b), BAR)
        return [[x, 1, 1, 1, 1, 0, 0, 5] for x in t][:limit]


@pytest.mark.parametrize("cut", [0, 4, 6])
def test_older_candles_are_fetched_once_also_after_a_cut_line(tmp_path, cut):
    end = P.ms("2026-12-01")
    m, box = Market(end), Candles(tmp_path / "c.npz")
    box.update(m, end)
    assert "GONEUSDT" not in box.rows and box.since == end - KEEP * DAY
    first = end - 300 * DAY
    m.asked, m.cut = [], cut
    if cut:
        with pytest.raises(Refused):
            Candles(tmp_path / "c.npz").update(m, end, first=first)
        m.cut = 0
    box = Candles(tmp_path / "c.npz")
    assert box.update(m, end, first=first) == 0
    for c, (a, b) in m.span.items():
        assert np.array_equal(box.rows[c][:, 0], np.arange(max(a, first), b, BAR)), c
    m.asked = []
    assert Candles(tmp_path / "c.npz").update(m, end, first=first) == 0
    assert "OLDUSDT" not in m.asked and "NEWUSDT" not in m.asked


def test_days_the_model_learned_from_are_refused():
    now = P.ms("2026-12-24") + 9 * 3600_000
    assert P.check("2026-11-24", "2026-12-24", now)
    for a, b in (("2026-06-30", "2026-07-30"), ("2026-12-20", "2026-12-25"), ("2026-12-10", "2026-12-01"), ("x", "2026-12-01")):
        with pytest.raises(ValueError):
            P.check(a, b, now)
    with pytest.raises(ValueError):
        P.check("2026-12-20", "2026-12-24", now - 2 * 3600_000)    # today's first candle has not closed


def test_a_past_run_touches_no_trade_and_reports_its_error(real):  # noqa: F811
    desk, fake = real
    before = desk.file.read_text()
    desk.begin("past", "x")
    with pytest.raises(ValueError):
        desk.begin("signal", "x")
    desk.look_back("2026-01-01", "2026-01-05")
    assert "أول يوم" in desk.job["error"] and not desk.job["busy"]
    assert desk.file.read_text() == before and not fake.orders
    with pytest.raises(ValueError):
        desk.chart("../x", 1, 2)
