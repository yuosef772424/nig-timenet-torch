"""Orders are never lost and never doubled, whatever the line does. ``python -m pytest tests/test_desk.py``."""
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from fake import COINS, KEY, SECRET, Fake  # noqa: E402

from app import desk as D  # noqa: E402
from app import library as L  # noqa: E402
from app import server as V  # noqa: E402
from app.candles import daily  # noqa: E402
from app.exchange import Unknown, cut  # noqa: E402

DAY = 86400_000


def make(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(D, "HOME", tmp_path)
    monkeypatch.setattr(V, "HOME", tmp_path)
    monkeypatch.setattr("app.exchange.time.sleep", lambda s: None)
    fake = Fake()
    monkeypatch.setenv("XS_DATA_URL", fake.url)
    monkeypatch.setenv("XS_TRADE_URL", fake.url)
    (tmp_path / "config.json").write_text(json.dumps({"mode": mode}))
    (tmp_path / f"keys-{mode}.json").write_text(json.dumps({"key": KEY, "secret": SECRET}))
    end = D.now() // DAY * DAY
    rows = [{"coin": c, "at": {n: (7.5 - i) / 8 for n in D.M.DAILY}, "risk": 0.1, "vol": v, "beta": 1.0, "atr": 5.0, "close": 100.0}
            for i, (c, v) in enumerate(zip(COINS, (.02, .04, .04, .04, .04, .04, .04, .02), strict=True))]
    day = str(np.datetime64(end, "ms").astype("datetime64[D]"))
    (tmp_path / f"signal-{day}.json").write_text(json.dumps({"day": day, "entry": end + DAY // 6, "due": D.now() + 5 * DAY,
                                                         "models": list(D.M.DAILY), "coins": rows}))
    desk = D.Desk()
    # an old file holds the old MANY: the new one's answer goes into the store as it keeps it, [place, share that calls it up]
    said = {r["coin"]: [r["at"]["many"], 0.5] for r in rows}
    desk.lib.store.keep(end, {("many", D.M.version("many")): said})
    desk.set({"capital": 1000, "share": 38})                       # three coins a side: .25 .125 .125
    return desk, fake


@pytest.fixture
def real(tmp_path, monkeypatch):
    return make(tmp_path, monkeypatch, "testnet")


def buy(desk, *coins):
    return desk.execute(desk.plan(list(coins))["id"])


def flat(fake):
    return not any(abs(q) > 1e-9 for q in fake.pos.values())


def test_a_trade_is_entered_protected_and_closed_at_its_target(real):
    desk, fake = real
    out = buy(desk, "C0USDT", "C7USDT")
    assert all(o["ok"] for o in out) and fake.pos["C0USDT"] > 0 > fake.pos["C7USDT"]
    lot = desk.open_lots()[0]
    assert lot["target"] == pytest.approx(lot["entry"] + 15) and lot["tp_live"]
    fake.move("C0USDT", 116)
    desk.watch()
    a = next(x for x in desk.state["lots"] if x["coin"] == "C0USDT")
    assert a["status"] == "closed" and a["reason"] == "وصلت الهدف" and desk.pnl(a) > 0
    desk.close(desk.open_lots()[0]["id"])
    assert flat(fake) and not desk.open_lots() and not any(o["status"] == "NEW" for o in fake.orders.values())


def test_an_entry_whose_answer_is_lost_is_found_and_not_sent_again(real):
    desk, fake = real
    fake.lose = 1
    assert buy(desk, "C0USDT")[0]["ok"] and fake.sent == 2          # the entry and its target
    assert fake.pos["C0USDT"] == desk.open_lots()[0]["qty"]


def test_an_entry_that_never_arrives_leaves_nothing_open(real):
    desk, fake = real
    fake.drop = 1
    out = buy(desk, "C0USDT")
    assert not out[0]["ok"] and flat(fake) and not desk.open_lots()


def test_a_program_that_dies_after_sending_finds_the_trade_on_the_next_start(real, monkeypatch):
    desk, fake = real
    fake.lose = 1
    find = D.Exchange.find
    monkeypatch.setattr(D.Exchange, "find", lambda *a: (_ for _ in ()).throw(Unknown("offline")))
    buy(desk, "C0USDT")
    assert desk.open_lots()[0]["status"] == "pending"
    monkeypatch.setattr(D.Exchange, "find", find)
    desk = D.Desk()
    desk.watch()
    lot = desk.open_lots()[0]
    assert lot["status"] == "open" and lot["qty"] == fake.pos["C0USDT"] and lot["tp_live"] and fake.sent == 2


def test_a_part_filled_entry_is_protected_and_closed_for_that_part(real):
    desk, fake = real
    fake.fill = 0.4
    buy(desk, "C0USDT")
    lot = desk.open_lots()[0]
    assert 0 < lot["qty"] < lot["want"] and lot["qty"] == fake.pos["C0USDT"]
    fake.fill = 1.0
    desk.close(lot["id"])
    assert flat(fake)


def test_a_lost_closing_order_is_not_sent_twice(real):
    desk, fake = real
    buy(desk, "C0USDT")
    lot, fake.lose, sent = desk.open_lots()[0], 1, fake.sent
    desk.close(lot["id"])
    assert flat(fake) and fake.sent == sent + 1 and not desk.open_lots()


def test_a_target_cancelled_by_hand_is_put_back(real):
    desk, fake = real
    buy(desk, "C0USDT")
    next(o for o in fake.orders.values() if o["status"] == "NEW")["status"] = "CANCELED"
    desk.watch()
    assert sum(o["status"] == "NEW" for o in fake.orders.values()) == 1 and desk.open_lots()[0]["tp_live"]


def test_a_position_closed_outside_is_seen_and_never_opened_the_other_way(real):
    desk, fake = real
    buy(desk, "C0USDT")
    fake.pos["C0USDT"] = 0
    assert desk.view()["differ"] == ["C0USDT"]
    desk.close(desk.open_lots()[0]["id"])
    assert flat(fake) and not desk.open_lots()


def test_a_due_trade_closes_by_itself_only_if_that_is_on(real):
    desk, fake = real
    buy(desk, "C0USDT")
    desk.open_lots()[0]["due"] = D.now() - 1
    desk.settings["auto_close"] = False
    desk.watch()
    assert desk.open_lots()
    desk.settings["auto_close"] = True
    desk.watch()
    assert flat(fake) and not desk.open_lots()


def test_what_a_plan_refuses(real):
    desk, fake = real
    with pytest.raises(ValueError):
        desk.plan(["C3USDT"])                                      # not one of the model's trades
    p = desk.plan(["C0USDT"])
    assert p["rows"][0]["usdt"] <= 1000 * 0.03
    desk.execute(p["id"])
    with pytest.raises(ValueError):
        desk.execute(p["id"])                                      # a plan is used once
    assert "اليوم" in desk.plan(["C0USDT"])["rows"][0]["why"]
    desk.open_lots()[0] |= {"side": -1, "day": "x"}
    assert "المعاكس" in desk.plan(["C0USDT"])["rows"][0]["why"]
    fake.hedge = True
    with pytest.raises(Exception, match="Hedge"):
        buy(desk, "C1USDT")


def test_the_limits_of_size_and_of_the_fall(real):
    desk, _ = real
    desk.set({"capital": 100})
    desk.set({"small": False})
    assert "أقل" in desk.plan(["C0USDT"])["rows"][0]["why"]          # 3 USDT is below the exchange's 5
    desk.set({"capital": 1000, "max_gross": 0.1, "fixed_usdt": 29})
    p = desk.plan(COINS)
    assert p["buy"] + p["sell"] <= 100 and any("الحد الأقصى" in r["why"] for r in p["rows"])
    desk.state["peaks"][""] = 250.0
    with pytest.raises(ValueError, match="موقوف"):
        desk.plan(["C0USDT"])
    with pytest.raises(ValueError):
        desk.set({"max_trade_pct": 90})


def test_a_small_capital_takes_the_smallest_orders_at_the_highest_leverage(real):
    desk, fake = real
    fake.own = 60
    p = desk.plan(COINS)
    good = [r for r in p["rows"] if not r["why"]]
    assert p["small"] and good and all(5 <= r["usdt"] < 5.3 for r in good)
    assert p["buy"] + p["sell"] <= 60 * 3 / 5 and abs(p["buy"] - p["sell"]) < 6
    assert {"C0USDT", "C7USDT"} & {r["coin"] for r in good}
    assert all(o["ok"] for o in desk.execute(p["id"]))
    assert set(fake.leverage) == {r["coin"] for r in good} and set(fake.leverage.values()) == {75}
    assert set(fake.margin.values()) == {"CROSSED"}
    again = desk.plan(COINS)                                       # today's fifth is spent
    assert again["buy"] + again["sell"] < 6
    fake.top = 20                                                  # a new account: the exchange allows it less
    assert desk.broker.prepare("C1USDT", True) == 20


def test_a_sell_with_a_coarse_tick_still_reaches_the_smallest_amount(real):
    desk, fake = real
    fake.own = 100
    fake.price |= {"C5USDT": 0.2345, "C6USDT": 0.0871, "C7USDT": 1.2345}   # the tick is 0.01
    p = desk.plan(["C5USDT", "C6USDT", "C7USDT"])
    assert any("كبير" not in r["why"] for r in p["rows"])
    for r in p["rows"]:
        limit = float(cut(r["price"] * 0.997, "0.01"))
        assert r["qty"] * limit >= 5


def test_a_large_capital_keeps_the_leverage_but_never_isolated_margin(real):
    desk, fake = real
    assert not desk.plan(["C0USDT"])["small"]
    buy(desk, "C0USDT")
    assert not fake.leverage and fake.margin == {"C0USDT": "CROSSED"}


def test_a_coin_whose_margin_cannot_be_set_is_not_traded(real, monkeypatch):
    desk, fake = real
    answer = fake.answer
    monkeypatch.setattr(fake, "answer", lambda h, u, p: {"code": -4048, "msg": "x"} if u.endswith("marginType") else answer(h, u, p))
    assert not buy(desk, "C0USDT")[0]["ok"] and not fake.orders and not desk.open_lots()


def test_live_needs_the_word(tmp_path, monkeypatch):
    desk, fake = make(tmp_path, monkeypatch, "live")
    p = desk.plan(["C0USDT"])
    with pytest.raises(ValueError):
        desk.execute(p["id"])
    assert not fake.orders and desk.execute(p["id"], "LIVE")[0]["ok"]


def test_paper_sends_nothing(tmp_path, monkeypatch):
    desk, fake = make(tmp_path, monkeypatch, "paper")
    buy(desk, "C0USDT", "C7USDT")
    fake.price["C7USDT"] = 80.0
    for x in desk.open_lots():
        x["seen"] -= 10_000
    desk.watch()
    assert [x["coin"] for x in desk.open_lots()] == ["C0USDT"] and not fake.orders
    short = next(x for x in desk.state["lots"] if x["coin"] == "C7USDT")
    assert desk.pnl(short) == pytest.approx(short["qty"] * 15, rel=0.01)
    assert desk.view()["total"] > 0


def test_the_page_opens_only_with_the_link_and_obeys_only_itself(real):
    desk, fake = real
    s = V.serve(desk, 0, "secret")
    s.server_close()
    port = s.server_port
    s = V.serve(desk, port, "secret")
    import threading
    threading.Thread(target=s.serve_forever, daemon=True).start()
    here = f"http://127.0.0.1:{port}"

    def ask(path, data=None, **head):
        r = urllib.request.Request(here + path, data=data, headers={k.replace("_", "-"): v for k, v in head.items()})
        try:
            return urllib.request.urlopen(r).status
        except urllib.error.HTTPError as e:
            return e.code
    good = {"Cookie": "xs=secret"}
    assert ask("/api/state") == 403 and ask("/api/state", Cookie="xs=wrong") == 403 and ask("/api/state", **good) == 200
    assert ask("/api/state", Host="evil.com", **good) == 403
    post = {"Content_Type": "application/json", **good}
    assert ask("/api/plan", b'{"coins":["C0USDT"]}', Origin="http://evil.com", **post) == 403
    assert ask("/api/plan", b'{"coins":["C0USDT"]}', **post) == 403
    assert ask("/api/plan", b'{"coins":["C0USDT"]}', Origin=here, **post) == 200
    assert SECRET not in json.dumps(desk.view()) and KEY not in json.dumps(desk.view())
    s.shutdown()


def test_a_page_that_leaves_before_its_answer_is_not_an_error(real, capfd):
    s = V.serve(real[0], 0, "secret")
    for e, shown in ((BrokenPipeError(32, "Broken pipe"), False), (ConnectionResetError(), False), (ValueError("a fault"), True)):
        try:
            raise e
        except Exception:
            s.handle_error(None, ("127.0.0.1", 1))
        assert bool(capfd.readouterr().err) == shown
    s.server_close()


def test_prices_go_on_the_grid():
    assert (cut(0.1 + 0.2, "0.1"), cut(1.239, "0.01"), cut(1.231, "0.01", True), cut(1234.5, "10"), cut(0.00001234, "0.0000010")) == (
        "0.3", "1.23", "1.24", "1230", "0.000012")


def test_a_day_with_a_missing_candle_is_unknown_and_funding_lands_on_its_day():
    end = 1000 * DAY
    t = np.arange(end - 10 * DAY, end, DAY // 6)
    r = np.stack([t, *[np.full(len(t), 5.0)] * 4, np.full(len(t), 9.0)], 1)
    paid = {"AUSDT": [[end - DAY + DAY // 6 + 5, 0.1]], "XUSDT": [[end - DAY, 1]]}
    m, days, coins = daily({"AUSDT": r, "BUSDT": np.delete(r, -8, 0)}, end, paid)
    assert coins == ["AUSDT", "BUSDT"] and days[-1].astype(int) == 1000
    assert m["qv"][-1, 0] == 54 and np.isnan(m["c"][-2, 1]) and np.isfinite(m["c"][-1]).all() and m["fund"][-2, 0] == 0.1


def test_the_state_survives_a_restart(real):
    desk, _ = real
    buy(desk, "C0USDT")
    assert D.Desk().open_lots() == desk.open_lots()


def timed(desk, monkeypatch, end=None):
    """A desk that follows PANEL's rule, with a list made at the last closed candle."""
    desk.set({"model": "panel8", "side": "buy"})
    coins = COINS[:3]
    bar = DAY // 6
    t = D.now() // bar * bar
    monkeypatch.setattr(L, "update", lambda *a, **k: (0, 0))
    row = {"weight": .1, "atr": 0.0, "close": 100.0, "by": ["panel"], "turn": 1.0, "seeds": 2, "mu": .01}
    monkeypatch.setattr(D.M.O, "timing", lambda *a: ([row | {"coin": c} for c in coins], 3))
    return t, bar


def test_panels_list_is_made_once_a_candle_and_its_trades_have_no_target(real, monkeypatch):
    desk, fake = real
    t, bar = timed(desk, monkeypatch)
    told = []
    monkeypatch.setattr(D, "tell", lambda *a: told.append(a))
    desk.timed["tried"] = 0
    monkeypatch.setattr(D, "now", lambda: t + 60_000)
    desk.tick()
    desk.tick()
    s = desk.offered()
    assert len(told) == 1 and (s["start"], s["due"], s["until"], s["wide"]) == (t, t + 2 * bar, t + bar, 3)
    p = desk.plan(["C0USDT"])
    monkeypatch.undo()                                             # orders are signed with the true time
    assert p["rows"][0]["target"] == 0 and not p["rows"][0]["why"]


def test_a_trade_of_panels_rule_is_closed_when_due_and_never_gets_a_target(real, monkeypatch):
    desk, fake = real
    timed(desk, monkeypatch)
    desk.scan()
    assert all(r["ok"] for r in buy(desk, "C0USDT", "C1USDT"))
    desk.watch()
    assert not [o for o in fake.orders.values() if o["type"] == "LIMIT" and o["status"] == "NEW"]
    lots = desk.open_lots()
    assert len(lots) == 2 and all(x["target"] == 0 and not x["tp_live"] for x in lots)
    lots[0]["due"] = D.now() - 1
    desk.tick()
    assert [x["status"] for x in lots] == ["closed", "open"] and lots[0]["reason"] == "انتهت المدة"


def test_a_failed_look_of_panels_rule_is_shown_and_tried_again_later(real, monkeypatch):
    desk, _ = real
    t, _ = timed(desk, monkeypatch)
    monkeypatch.setattr(L, "update", lambda *a, **k: (9, 9))
    monkeypatch.setattr(D, "now", lambda: t + 60_000)
    with pytest.raises(ValueError):
        desk.tick()
    assert desk.timed["error"] and not desk.timed["busy"]
    desk.tick()                                                    # within the minute: no second try
    with pytest.raises(ValueError):
        desk.plan(["C0USDT"])


def test_on_paper_every_model_and_side_has_its_own_book(tmp_path, monkeypatch):
    desk, _ = make(tmp_path, monkeypatch, "paper")
    desk.set({"fixed_usdt": 100, "max_trade_pct": 10, "max_gross": .1})
    assert buy(desk, "C0USDT")[0]["ok"]
    desk.set({"side": "sell"})
    assert {r["coin"] for r in desk.offered()["coins"] if r["weight"]} == {"C5USDT", "C6USDT", "C7USDT"}
    assert buy(desk, "C7USDT")[0]["ok"]                            # the first book is full, this one is empty
    assert not buy(desk, "C6USDT") and desk.plan(["C6USDT"])["rows"][0]["why"]
    desk.set({"model": "many"})
    assert buy(desk, "C7USDT")[0]["ok"]
    desk.watch()
    assert set(desk.state["peaks"]) == {"master both", "master sell", "many sell"}
    desk.state["peaks"]["many sell"] = 900.0
    with pytest.raises(ValueError, match="موقوف"):
        desk.plan(["C6USDT"])
    desk.set({"model": "ir"})
    assert not desk.plan(["C6USDT"])["rows"][0]["why"]
    assert [x["choice"]["model"] for x in D.Desk().state["lots"]] == ["master", "master", "many"]


def test_the_state_of_an_older_version_is_understood(tmp_path, monkeypatch):
    desk, _ = make(tmp_path, monkeypatch, "paper")
    buy(desk, "C0USDT")
    old = json.loads(desk.file.read_text())
    del old["peaks"], old["lots"][0]["choice"]
    for k in ("model", "side", "share"):
        del old["settings"][k]
    old["settings"]["strategy"], old["peak"] = "panel5", 12.0
    desk.file.write_text(json.dumps(old))
    desk = D.Desk()
    assert [desk.settings[k] for k in ("model", "side", "share")] == ["panel", "buy", 5.0]
    assert desk.state["peaks"] == {"panel buy": 12.0} and desk.open_lots()[0]["choice"]["model"] == "panel"
    desk.set({"capital": 900})
    assert D.Desk().settings["model"] == "panel" and desk.view()["lots"]


def test_a_choice_that_does_not_exist_is_refused(real):
    desk, _ = real
    for bad in ({"model": "x"}, {"side": "x"}, {"share": 101}, {"share": -1}, {"model": "all"}, {"model": "panel8", "side": "sell"}):
        with pytest.raises(ValueError):
            desk.set(bad)
    assert desk.settings["model"] == "master" and desk.settings["side"] == "both"


def test_without_a_line_nothing_waits_for_every_trade_and_a_test_can_start(tmp_path, monkeypatch):
    desk, _ = make(tmp_path, monkeypatch, "paper")
    buy(desk, "C0USDT", "C1USDT", "C2USDT", "C5USDT", "C6USDT", "C7USDT")
    asked = []

    def dead(req, timeout):
        asked.append(req.full_url)
        raise OSError("unreachable")

    monkeypatch.setattr("app.exchange.urllib.request.urlopen", dead)
    with pytest.raises(Unknown):
        desk.watch()
    assert len(asked) <= 9 and len(desk.open_lots()) >= 4          # two trades and the prices, three tries each
    assert "اتصال" in desk.view(60)["error"]
    n = len(asked)
    assert "اتصال" in desk.view(60)["error"] and len(asked) == n and desk.view()["error"] and len(asked) > n
    with desk.lock:                                                # the check of the trades holds it: a test starts all the same
        t = threading.Thread(target=desk.begin, args=("past", "x"), daemon=True)
        t.start()
        t.join(2)
        assert desk.job["busy"]
