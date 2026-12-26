"""Past days: what was not known then is not used, and every trade is counted once. ``python -m pytest tests/test_past.py``."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from test_desk import real  # noqa: E402, F401

from app import desk as D  # noqa: E402
from app import models as M  # noqa: E402
from app import older as O  # noqa: E402
from app import past as P  # noqa: E402
from app.candles import BAR, DAY  # noqa: E402
from app.sizing import CHOICE, choose  # noqa: E402

T = P.ms("2026-08-03") + BAR
NONE = (np.empty(0), np.empty(0))
RULE = {"live": True, "tick": "0.01", "step": "0.001", "min_qty": 0.001, "max_qty": 1e6, "min_usdt": 5}
SET = {k: v[0] for k, v in D.SETTINGS.items()} | CHOICE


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


def row(c, at, **more):
    """``at``: one place for every model, or a place for each."""
    places = at if isinstance(at, dict) else dict.fromkeys(M.DAILY, at)
    return {"coin": c, "at": places, "risk": 0.0, "vol": .05, "beta": 1.0, "atr": 20.0, "close": 100.0} | more


def play(days, box, rules, end=T + 7 * DAY, **more):
    return P.replay(days, P.Market(box, {}, end), rules, SET | more)


def test_the_days_add_up_and_the_desk_rules_hold():
    coins = [f"C{i}USDT" for i in range(8)]
    box = {c: flat(90) for c in coins}
    box["C0USDT"][24:, 1:5] = 110                                  # from the second day on
    up = [(7.5 - i) / 8 for i in range(8)]
    days = [{"day": P.name(T + d * DAY), "entry": T + d * DAY, "coins": [row(c, u) for c, u in zip(coins, p, strict=True)]}
            for d, p in enumerate((up, [0.01, up[7], *up[1:7]]))]
    rules = dict.fromkeys(coins, RULE)
    out = play(days, box, rules, capital=1000, max_trade_pct=10, share=50)
    first = [x for x in out["trades"] if x["day"] == days[0]["day"]]
    assert len(first) == 8 and all(x["usdt"] == pytest.approx(25) for x in first)
    assert "المعاكس" in next(x["why"] for x in out["trades"] if x["day"] == days[1]["day"] and x["coin"] == "C0USDT")
    assert out["net"] == pytest.approx(sum(x["usdt"] * x["net"] for x in out["trades"])) == pytest.approx(out["curve"][-1][1], abs=1e-3)
    assert out["net"] == pytest.approx(out["buy"] + out["sell"]) and out["won"] == 1 and out["entered"] == out["closed"]
    small = play(days, box, rules, capital=60, share=50)
    got = [x["usdt"] for x in small["trades"] if x["usdt"]]
    assert got and max(got) < 5.3 and sum(x["usdt"] for x in small["trades"] if x["day"] == days[0]["day"]) <= 36


def test_any_share_of_the_coins_and_one_side_alone():
    coins = [row(f"C{i}USDT", (9.5 - i) / 10) for i in range(10)]
    def pick(side, share, model="master"):
        return {r["coin"][1]: round(r["weight"], 4) for r in choose(coins, model, side, share) if r["weight"]}
    assert pick("buy", 0) == {"0": 1.0} and pick("sell", 0) == {"9": -1.0} and pick("both", 0) == {"0": .5, "9": -.5}
    assert pick("buy", 20) == {"0": .5, "1": .5} and pick("sell", 20) == {"9": -.5, "8": -.5}
    assert set(pick("buy", 100)) == set("0123456789") and len(pick("sell", 100)) == 8     # the riskiest fifth is dropped
    assert sum(pick("sell", 100).values()) == pytest.approx(-1, abs=1e-3)
    both = pick("both", 100)
    assert {c for c, w in both.items() if w > 0} == set("01234") and {c for c, w in both.items() if w < 0} < set("56789")
    assert pick("sell", 20, "ir") == pick("sell", 20)


def test_of_the_sells_the_riskiest_fifth_is_dropped():
    coins = [row(f"C{i}USDT", (9.5 - i) / 10, risk=.9 if i == 7 else .1) for i in range(10)]
    got = {r["coin"]: r for r in choose(coins, "many", "sell", 50)}
    assert got["C7USDT"]["dropped"] and not got["C7USDT"]["weight"] and got["C7USDT"]["plain"] == -.2
    assert sum(r["weight"] for r in got.values()) == pytest.approx(-1) and sum(r["weight"] < 0 for r in got.values()) == 4


def test_a_small_capital_never_trades_more_than_it_has_on_one_side():
    box = {f"C{i}USDT": flat(90) for i in range(7)}
    days = [{"day": P.name(T), "entry": T, "coins": [row(c, (6.5 - i) / 7) for i, c in enumerate(box)]}]
    rules = dict.fromkeys(box, RULE)
    out = play(days, box, rules, capital=1000, max_trade_pct=10, side="buy", share=29)
    assert [x["usdt"] for x in out["trades"]] == [100, 100] and out["sell"] == 0
    low = play(days, box, rules, capital=40, side="sell", share=100)
    assert 0 < sum(x["usdt"] for x in low["trades"]) <= 40 / 5 and low["buy"] == 0


def rows_of_three():
    return [row("AUSDT", {"master": .99, "panel": .5, "ir": .9}), row("BUSDT", {"master": .97, "panel": .8}),
            row("CUSDT", {"master": .5}), row("DUSDT", {"master": .4}), row("EUSDT", {"master": .3, "panel": .9, "ir": .4}),
            row("FUSDT", {"master": .02, "ir": .7}), row("GUSDT", {"panel": .7, "ir": .8}, risk=None)]


def test_every_model_nominates_and_the_owner_sees_who():
    rows = rows_of_three()
    want = {"master": "AB", "panel": "EB", "ir": "AG", "all": "AEBG"}
    for how, coins in want.items():
        out = choose(rows, how, "buy", 40)
        got = [r for r in out if r["weight"]]
        assert {r["coin"][0] for r in got} == set(coins) and all(r["weight"] == 1 / len(coins) for r in got), how
        assert out[:len(got)] == got and len(out) == (7 if how == "all" else sum(how in r["at"] for r in rows))
    by = {r["coin"][0]: r for r in choose(rows, "all", "buy", 40)}
    assert (by["A"]["by"], by["G"]["by"], by["C"]["by"]) == (["master", "ir"], ["ir"], [])
    assert next(r for r in choose(rows, "ir", "buy", 80) if r["coin"] == "FUSDT")["against"] and not by["A"]["against"]
    assert {r["coin"][0] for r in choose(rows, "all", "sell", 0) if r["weight"]} == {"F", "A", "E"} and rows == rows_of_three()


def test_the_choices_of_earlier_versions_still_exist():
    from app.sizing import OLD, valid
    for old in OLD.values():
        assert tuple(valid(dict(zip(("model", "side", "share"), old, strict=True))).values()) == old


def test_a_small_capital_takes_from_every_model_in_turn():
    rows, box = rows_of_three(), {f"{c}USDT": flat(90) for c in "ABCDEFG"}
    days = [{"day": P.name(T), "entry": T, "coins": rows}]
    out = play(days, box, dict.fromkeys(box, RULE), capital=85, model="all", side="buy", share=40)
    in_ = {x["coin"][0] for x in out["trades"] if x["usdt"]}
    assert len(out["trades"]) == 4 and in_ == {"A", "E", "B"} and set(out["by"]) == {"master", "panel", "ir"}
    assert json.loads(json.dumps(out["by"]))["panel"]["n"] == 2 and out["sell"] == 0    # it is kept in a file


def test_the_older_models_see_only_closed_whole_candles_and_rank_the_coins():
    net, rng, end = O.load(), np.random.default_rng(1), T - BAR
    n = O.BARS + O.WARM + 20
    box = {}
    for c in net[1][:30]:
        p = 100 * np.exp(np.cumsum(rng.normal(0, .02, n)))
        box[c] = np.c_[end + (np.arange(n) - n + 5) * BAR, p, p * 1.01, p * .99, p, rng.uniform(1e6, 2e6, n)]
    def judge():
        return [O.judge(box, end, BAR, net, n) for n in O.NAMES]

    first = judge()
    assert [len(v) for v in first] == [30, 30] and first[0] != first[1]
    for r in box.values():
        r[r[:, 0] >= end, 1:5] *= 3                                # what comes after the decision changes nothing
    assert judge() == first
    gap, dead = list(box)[:2]
    box[gap], box[dead] = np.delete(box[gap], 60, 0), box[dead][:-8]
    assert len(judge()[0]) == 28 and not {gap, dead} & set(judge()[0])
    assert O.judge(dict(list(box.items())[:15]), end, BAR, net, "ir") == {}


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
    coin = {"atr": 0.0, "by": ["panel"], "turn": 2.0, "close": 100.0}
    day = [coin | {"coin": "AUSDT", "weight": .1}, coin | {"coin": "BUSDT", "weight": .05}]
    days = [{"day": P.moment(T + k * BAR), "entry": T + k * BAR, "coins": day} for k in range(3)]
    rules = dict.fromkeys(box, RULE)
    out = play(days, box, rules, T + 3 * DAY, capital=1000, max_trade_pct=10, model="panel8", side="buy")
    a = [x for x in out["trades"] if x["coin"] == "AUSDT"]
    assert [x["usdt"] for x in a] == pytest.approx([50] * 3, abs=.2) and [x["closed"] - x["opened"] for x in a] == [2 * BAR] * 3
    assert [x["net"] for x in a] == pytest.approx([.1 - .0016, .1 - .0016, -.0016]) and {x["reason"] for x in a} == {"time"}
    assert out["trades"][1]["usdt"] == 25 and out["whole"] == pytest.approx(sum(x["weight"] / 2 * x["net"] for x in out["trades"]) * 100)
    assert out["net"] == pytest.approx(out["curve"][-1][1], abs=1e-3)


def test_no_model_learned_from_the_days_of_the_past_test():
    assert all(m.learned < P.FIRST for m in (*M.DAILY.values(), *M.TIMED.values()))
    for m in M.public():
        assert m["label"] and m["about"] and m["sides"] and set(m["record"]) <= set(m["sides"])
        assert all(set(r) >= {"net", "won", "fall", "year"} for side in m["record"].values() for r in side.values())


def test_the_choice_changes_the_offer_and_not_the_signal(real):  # noqa: F811
    desk, _ = real
    desk.set({"side": "buy", "share": 0})
    assert {r["coin"] for r in desk.offered()["coins"] if r["weight"]} == {"C0USDT"} and len(desk.signal()["coins"]) == 8
    with pytest.raises(ValueError):
        desk.plan(["C7USDT"])
    assert D.Desk().settings["side"] == "buy"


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


def test_a_model_that_leans_buys_the_share_it_calls_up_and_the_same_number_of_trades_in_all():
    def coins(up):
        return [row(f"C{i}USDT", {"many": (9.5 - i) / 10}) | {"up": {"many": float(i < up)}} for i in range(10)]

    def picks(up, share=20, side="both"):
        got = [r for r in choose(coins(up), "many", side, share) if r["weight"]]
        return "".join(r["coin"][1] for r in got if r["weight"] > 0), "".join(sorted(r["coin"][1] for r in got if r["weight"] < 0)), got

    assert picks(10)[:2] == ("0123", "") and picks(0)[:2] == ("", "6789")          # 20 % a side: four trades in all
    assert picks(5)[:2] == ("01", "89") and picks(7)[:2] == ("012", "9")
    assert all(abs(r["weight"]) == .25 for r in picks(7)[2]) and sum(abs(r["weight"]) for r in picks(5)[2]) == pytest.approx(1)
    assert picks(10, side="sell")[1] == "89"                                       # one side alone is the owner's choice
    assert picks(5, share=100)[0] == "01234" and len(picks(5, share=100)[1]) == 4  # of the five sells the riskiest is dropped
    assert picks(7, share=0)[:2] == ("0", "9") and picks(9, share=0)[:2] == ("01", "")


def test_all_models_together_leaves_out_the_experiment_beside_master():
    coins = [row(f"C{i}USDT", {"master": (9.5 - i) / 10, "masterside": (i + .5) / 10}) | {"up": {"masterside": 1.0}} for i in range(10)]
    got = {r["coin"][1]: r for r in choose(coins, "all", "buy", 10) if r["weight"]}
    assert set(got) == {"0"} and got["0"]["by"] == ["master"]
    assert {r["coin"][1] for r in choose(coins, "masterside", "both", 10) if r["weight"]} == {"9", "8"}

