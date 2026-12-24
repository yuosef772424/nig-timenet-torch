"""Past days: what was not known then is not used, and every trade is counted once. ``python -m pytest tests/test_past.py``."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from test_desk import real  # noqa: E402, F401

from app import desk as D  # noqa: E402
from app import engine as E  # noqa: E402
from app import older as O  # noqa: E402
from app import past as P  # noqa: E402
from app.candles import BAR, DAY, KEEP, Candles  # noqa: E402
from app.exchange import Refused  # noqa: E402
from app.sizing import RULES, STRATEGIES, choose  # noqa: E402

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
    assert got == {"C0USDT": .5, "C1USDT": .5} and [r["weight"] for r in choose(coins, "both")] == [r["weight"] for r in coins]
    box = {r["coin"]: flat(90) for r in coins}
    days = [{"day": P.name(T), "coins": coins}]
    out = P.replay(days, box, [], dict.fromkeys(box, RULE), SET | {"capital": 1000, "max_trade_pct": 10, "strategy": "buy5"}, T + 7 * DAY)
    assert [x["usdt"] for x in out["trades"]] == [100, 100] and out["sell"] == 0
    low = P.replay(days, box, [], dict.fromkeys(box, RULE), SET | {"capital": 40, "strategy": "buy5"}, T + 7 * DAY)
    assert sum(x["usdt"] for x in low["trades"]) <= 40 / 5         # never more than the capital, whatever ``small_gross`` says


def rows_of_three():
    coin = {"risk": 0, "atr": 20.0, "close": 100.0, "plain": 0.0, "dropped": False}
    return [coin | r for r in (
        {"coin": "AUSDT", "score": .99, "weight": .3, "panel": .5, "ir": .99}, {"coin": "BUSDT", "score": .97, "weight": .2, "panel": .96},
        {"coin": "CUSDT", "score": .91, "weight": .1}, {"coin": "DUSDT", "score": .9, "weight": .1},
        {"coin": "EUSDT", "score": .5, "weight": 0.0, "panel": .98, "ir": .4}, {"coin": "FUSDT", "score": .02, "weight": -.7, "ir": .96},
        {"coin": "GUSDT", "score": None, "risk": None, "weight": 0.0, "panel": .97, "ir": .97})]


def test_every_model_nominates_and_the_owner_sees_who():
    rows = rows_of_three()
    want = {"buy5": "AB", "panel5": "EGB", "ir5": "AGF", "nominees": "GABEF"}
    for how, coins in want.items():
        got = [r for r in choose(rows, how) if r["weight"]]
        assert {r["coin"][0] for r in got} == set(coins) and all(r["weight"] == 1 / len(coins) for r in got)
        assert len(choose(rows, how)) == len(rows) and (how == "nominees" or [r["coin"][0] for r in got] == list(coins))
    by = {r["coin"][0]: r for r in choose(rows, "nominees")}
    assert (by["A"]["by"], by["G"]["by"], by["C"]["by"]) == (["master", "ir"], ["panel", "ir"], [])
    assert by["F"]["against"] and not by["A"]["against"]
    assert set(want) | {"both", "panel8"} == set(RULES) == set(STRATEGIES) | {"panel8"} and rows == rows_of_three()


def test_a_small_capital_takes_from_every_model_in_turn():
    rows, box = rows_of_three(), {f"{c}USDT": flat(90) for c in "ABCDEFG"}
    days = [{"day": P.name(T), "coins": rows}]
    rules = dict.fromkeys(box, RULE)
    out = P.replay(days, box, [], rules, SET | {"capital": 85, "strategy": "nominees"}, T + 7 * DAY)
    in_ = {x["coin"][0] for x in out["trades"] if x["usdt"]}
    assert len(out["trades"]) == 5 and in_ == {"A", "E", "B"} and set(out["by"]) == {"master", "panel", "ir"}
    assert json.loads(json.dumps(out["by"]))["panel"]["n"] == 2 and out["sell"] == 0    # it is kept in a file


def test_the_older_models_see_only_closed_whole_candles_and_rank_the_coins():
    net, rng, end = O.load(), np.random.default_rng(1), T - BAR
    n = O.BARS + O.WARM + 20
    box = {}
    for c in net[1][:30]:
        p = 100 * np.exp(np.cumsum(rng.normal(0, .02, n)))
        box[c] = np.c_[end + (np.arange(n) - n + 5) * BAR, p, p * 1.01, p * .99, p, rng.uniform(1e6, 2e6, n)]
    first = O.standing(box, end, BAR, net)
    assert len(first) == 30 and sum(v["panel"] >= O.TOP for v in first.values()) == sum(v["ir"] >= O.TOP for v in first.values()) == 2
    for r in box.values():
        r[r[:, 0] >= end, 1:5] *= 3                                # what comes after the decision changes nothing
    assert O.standing(box, end, BAR, net) == first
    gap, dead = list(box)[:2]
    box[gap], box[dead] = np.delete(box[gap], 60, 0), box[dead][:-8]
    assert len(O.standing(box, end, BAR, net)) == 28 and not {gap, dead} & set(O.standing(box, end, BAR, net))
    assert O.standing(dict(list(box.items())[:15]), end, BAR, net) == {}


def test_panels_rule_buys_only_above_its_line_and_half_for_one_seed(monkeypatch):
    net, n, end = O.load(), O.BARS + O.WARM + 1, T
    box = {c: np.c_[end + (np.arange(n + 3) - n) * BAR, np.full((n + 3, 4), 50.0), np.ones(n + 3)] for c in net[1][:25]}
    mu = {0: np.full(25, -.001), 1: np.full(25, -.001)}
    mu[0][:3], mu[1][:2], mu[1][2] = O.LINES[0], .01, O.LINES[1] - 1e-9
    seen = []

    def forecast(x, w):
        seen.append(x.shape)
        return mu[0] if w is net[0]["panel0"] else mu[1]

    monkeypatch.setattr(O, "forecast", forecast)
    rows, wide = O.timing(box, end, BAR, net)
    got = {r["coin"]: r["weight"] * len(net[1]) for r in rows if r["weight"]}
    assert got == dict(zip(net[1][:3], (1, 1, .5), strict=True)) and wide == 3 and len(rows) == 25 and seen == [(25, 32, 3)] * 2


def test_the_quick_reading_of_panel_is_the_full_one():
    net, rng, n = O.load(), np.random.default_rng(2), O.BARS + O.WARM + 1
    p = 100 * np.exp(np.cumsum(rng.normal(0, .02, (25, n)), 1))
    box = {c: np.c_[T + (np.arange(n) - n) * BAR, q, q * 1.01, q * .99, q, np.ones(n)] for c, q in zip(net[1], p, strict=False)}
    a, b = (O.windows(box, net[1], T, BAR, quick)[1] for quick in (True, False))
    assert np.allclose(a, b[..., :3]) and np.allclose(*(O.forecast(x, net[0]["panel0"]) for x in (a, b)))


def test_panels_trades_last_eight_hours_without_a_target_and_overlap():
    box = {"AUSDT": flat(90), "BUSDT": flat(90)}
    box["AUSDT"][14:, 1:5], box["AUSDT"][12, 2] = 110, 900         # two candles after the first entry; a spike no target may catch
    coin = {"atr": 0.0, "by": ["panel"], "turn": 2.0, "close": 100.0, "score": None}
    day = [coin | {"coin": "AUSDT", "weight": .1}, coin | {"coin": "BUSDT", "weight": .05}]
    days = [{"day": P.moment(T + k * BAR), "start": T + k * BAR, "coins": day} for k in range(3)]
    rules = dict.fromkeys(box, RULE)
    out = P.replay(days, box, [], rules, SET | {"capital": 1000, "max_trade_pct": 10, "strategy": "panel8"}, T + 3 * DAY)
    a = [x for x in out["trades"] if x["coin"] == "AUSDT"]
    assert [x["usdt"] for x in a] == pytest.approx([50] * 3, abs=.2) and [x["closed"] - x["opened"] for x in a] == [2 * BAR] * 3
    assert [x["net"] for x in a] == pytest.approx([.1 - .0016, .1 - .0016, -.0016]) and {x["reason"] for x in a} == {"time"}
    assert out["trades"][1]["usdt"] == 25 and out["model"] == pytest.approx(sum(x["weight"] / 2 * x["net"] for x in out["trades"]) * 100)
    assert out["net"] == pytest.approx(out["curve"][-1][1], abs=1e-3)


def test_a_day_only_master_had_judged_is_judged_again(tmp_path, monkeypatch):
    past, calls = P.Past(tmp_path, None, lambda t: None), []
    (tmp_path / "past" / "day-2026-08-03.json").write_text('{"day": "2026-08-03", "coins": []}')

    class Box:
        rows = {}

        def daily(self, end, paid, keep):
            return {}, np.array(["2026-08-03"], "datetime64[D]"), ["AUSDT", "BUSDT"]

    def predict(*a):
        calls.append(1)
        return {"score": np.array([.9, np.nan]), "risk": np.array([.1, np.nan]), "weight": np.array([.5, 0]), "plain": np.array([.5, 0]),
                "dropped": np.zeros(2, bool), "atr": np.ones(2), "close": np.ones(2), "universe": np.array([True, False])}

    monkeypatch.setattr(E, "predict", predict)
    monkeypatch.setattr(E, "load_model", dict)
    monkeypatch.setattr(O, "standing", lambda *a: {"BUSDT": {"panel": .99, "ir": .2}})
    for _ in range(2):
        got = past.signals(["2026-08-03"], Box(), type("F", (), {"rows": []}))[0]["coins"]
    assert len(calls) == 1 and [r["coin"] for r in got] == ["AUSDT", "BUSDT"] and got[1]["score"] is None and got[1]["panel"] == .99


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
