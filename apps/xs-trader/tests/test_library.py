"""Nothing is fetched or computed twice, and nothing kept is lost. ``python -m pytest tests/test_library.py``."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).parents[1]), str(Path(__file__).parent)]
from test_past import RULE, SET, row  # noqa: E402

from app import candles as C  # noqa: E402
from app import engine as E  # noqa: E402
from app import library as L  # noqa: E402
from app import models as M  # noqa: E402
from app import past as P  # noqa: E402
from app.candles import BAR, DAY, KEEP  # noqa: E402
from app.exchange import Refused  # noqa: E402
from app.store import GONE, Store  # noqa: E402

END = P.ms("2026-12-01")


class Exchange:
    """Coins: one old, one listed lately, one that stopped, one only announced, one that came and went. ``cut``: refuses from then on."""

    def __init__(self, monkeypatch, end=END):
        self.end, self.asked, self.cut, self.fees = end, [], 0, []
        self.span = {"OLDUSDT": (0, GONE), "NEWUSDT": (END - 30 * DAY, GONE), "GONEUSDT": (0, END - 20 * DAY),
                     "BRIEFUSDT": (END - 60 * DAY, END - 40 * DAY)}
        self.live = {"OLDUSDT", "NEWUSDT"}
        monkeypatch.setattr(C.time, "time", lambda: self.end / 1000 + 60)
        monkeypatch.setattr(C.time, "sleep", lambda s: None)

    def rules(self, every=False):
        self.asked.append("rules")
        return {c: RULE | {"live": c in self.live} for c in (*self.span, "SOONUSDT") if every or c in self.live}

    def get(self, path, startTime, endTime, limit, symbol="", interval=""):
        if self.cut and len(self.asked) >= self.cut:
            raise Refused(-1003, "Too many requests")
        self.asked.append(symbol or "fees")
        if path.endswith("fundingRate"):
            return [{"symbol": "OLDUSDT", "fundingTime": t, "fundingRate": "0.001"} for t in range(startTime, endTime, DAY // 3)]
        if symbol not in self.span:
            raise Refused(-1122, "Invalid symbol status.")
        a, b = self.span[symbol]
        t = range(max(startTime, a), min(endTime + 1, b, self.end), BAR)
        return [[x, 1, 1, 1, 1, 0, 0, 5] for x in t][:limit]

    def news(self):
        got, self.asked = self.asked, []
        return sorted(got)


def whole(store, m, a, b):
    rows = store.candles(a, b)
    want = {c: np.arange(max(a, x), max(a, x, min(b, y)), BAR) for c, (x, y) in m.span.items()}
    return all(np.array_equal(rows.get(c, np.empty((0, 6)))[:, 0], t) for c, t in want.items())


@pytest.mark.parametrize("cut", [0, 2, 5, 7])
def test_a_candle_is_asked_for_once_also_after_a_cut_line_and_never_thrown_away(tmp_path, monkeypatch, cut):
    m, s = Exchange(monkeypatch), Store(tmp_path / "data.db")
    assert C.update(s, m, END - KEEP * DAY, END)[0] == 0 and whole(s, m, END - KEEP * DAY, END)
    m.news()
    assert C.update(s, m, END - KEEP * DAY, END) == (0, 0) and not m.news()
    first = END - 400 * DAY                                        # older days
    m.cut = cut
    if cut:
        with pytest.raises(Refused):
            C.update(s, m, first, END)
        m.cut = 0
    s.close()
    s = Store(tmp_path / "data.db")
    assert C.update(s, m, first, END)[0] == 0 and whole(s, m, first, END)
    m.news()
    m.end = END + DAY                                              # a day later: one request a trading coin, none for the others
    assert C.update(s, m, first, m.end) == (0, 2) and m.news() == ["NEWUSDT", "OLDUSDT", "rules"]
    assert whole(s, m, first, m.end) and C.update(s, m, END - 3 * DAY, END - DAY) == (0, 0) and not m.news()


def test_a_span_in_the_past_is_not_asked_again_and_the_rest_comes_with_it(tmp_path, monkeypatch):
    m, s = Exchange(monkeypatch), Store(tmp_path / "data.db")
    a, b = END - 100 * DAY, END - 90 * DAY                         # before two of the coins came
    assert C.update(s, m, a, b)[0] == 0
    m.news()
    assert C.update(s, m, a, END) == (0, 0) and not m.news() and whole(s, m, a, END)


def test_a_late_last_candle_and_a_coin_that_trades_again(tmp_path, monkeypatch):
    m, s = Exchange(monkeypatch), Store(tmp_path / "data.db")
    m.span["OLDUSDT"] = (0, END - BAR)
    assert C.update(s, m, END - 9 * DAY, END)[0] == 1
    m.span["OLDUSDT"], m.span["GONEUSDT"] = (0, GONE), (0, GONE)
    m.live.add("GONEUSDT")
    m.end = END + DAY
    C.rules(s, m, m.end)
    assert C.update(s, m, END - 9 * DAY, END + DAY)[0] == 0
    assert whole(s, m, END - 9 * DAY, END + DAY)


def test_funding_is_fetched_by_whole_days_once(tmp_path, monkeypatch):
    m, s = Exchange(monkeypatch), Store(tmp_path / "data.db")
    assert C.update_fees(s, m, END - 3 * DAY, END - DAY // 2) == 3 and len(m.news()) == 3
    assert C.update_fees(s, m, END - 5 * DAY, END) == 3 and C.update_fees(s, m, END - 5 * DAY, END) == 0      # two older, one unfinished
    t = [x[0] for x in s.fees(END - 5 * DAY, END)["OLDUSDT"]]
    assert t == list(range(END - 5 * DAY, END, DAY // 3)) and s.fees(END - DAY, END - 1)["OLDUSDT"][0][0] == END - DAY


def test_no_more_funding_is_asked_in_five_minutes_than_the_exchange_allows(monkeypatch):
    clock, asked = [0.0], []

    class Api:
        def get(self, *a, **k):
            asked.append(clock[0])
            clock[0] += .1
            return []

    monkeypatch.setattr(C, "PAGES", C.deque(maxlen=450))
    monkeypatch.setattr(C.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(C.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    for _ in range(1200):
        C.funding(Api(), 1, 0)
    assert asked[449] < 46 and all(b - a >= 299.9 for a, b in zip(asked, asked[450:], strict=False)) and asked[-1] < 660


def test_a_write_is_whole_or_not_there_and_a_damaged_file_is_put_aside(tmp_path):
    s = Store(tmp_path / "data.db")
    s.keep(1, {("one", "v"): {"A": 1.5}})
    with pytest.raises(RuntimeError), s.writing() as db:
        db.execute("delete from answers")
        raise RuntimeError
    assert s.answer("one", "v", 1) == {"A": 1.5} and s.answer("one", "w", 1) is None
    s.settle()
    s.close()
    b = bytearray((tmp_path / "data.db").read_bytes())
    b[100:9000] = bytes(8900)
    (tmp_path / "data.db").write_bytes(b)
    s = Store(tmp_path / "data.db")
    assert s.broken and (tmp_path / s.broken).exists() and s.answer("one", "v", 1) is None
    s.keep(1, {("one", "v"): {}})


class Day:
    """A judged day without candles."""
    coins, rows, end = ["AUSDT", "BUSDT", "CUSDT"], {}, 0

    def __init__(self, *a):
        pass

    def facts(self, net):
        return {k: np.array(v) for k, v in {"risk": [.1, .2, np.nan], "vol": [.1] * 3, "beta": [1.] * 3, "atr": [1., 1, np.nan],
                                            "close": [1.] * 3}.items()}


def fake_model(calls, n, score, rev=1):
    return M.Model(n, n, "", "2025-01-01", lambda day: calls.append(n) or score, lambda z: (0, 0), (), rev)


@pytest.fixture
def lib(tmp_path, monkeypatch):
    m = Exchange(monkeypatch)
    monkeypatch.setattr(E, "Day", Day)
    monkeypatch.setattr(M, "risk_net", dict)
    return L.Library(tmp_path, m), m


def test_a_new_or_changed_model_judges_the_kept_days_and_the_others_do_not_again(lib, monkeypatch):
    lib, m = lib
    calls, t = [], END - 9 * DAY
    monkeypatch.setattr(M, "DAILY", {"one": fake_model(calls, "one", {"AUSDT": 5.0, "CUSDT": 7.0})})

    def judged():
        lib.judge([t])
        s = lib.day(t)
        return s["models"], {r["coin"]: r["at"] for r in s["coins"]}

    assert judged() == judged() == (["one"], {"AUSDT": {"one": .25}}) and calls == ["one"]      # C has no ATR: it cannot be traded
    assert lib.store.answer("one", M.version("one"), t) == {"AUSDT": 5.0, "CUSDT": 7.0}         # as it came out of the model
    m.news()
    monkeypatch.setitem(M.DAILY, "two", fake_model(calls, "two", {"AUSDT": 1.0, "BUSDT": 2.0}))
    assert judged() == judged() == (["one", "two"], {"AUSDT": {"one": .25, "two": .25}, "BUSDT": {"two": .75}}) and calls == ["one", "two"]
    monkeypatch.setitem(M.DAILY, "one", fake_model(calls, "one", {"AUSDT": 5.0, "BUSDT": 4.0}, rev=2))
    assert judged()[1]["AUSDT"] == {"one": .75, "two": .25} and calls == ["one", "two", "one"] and not m.news()
    assert lib.latest()["day"] == P.name(t)


def test_a_past_test_is_made_once_and_another_amount_needs_neither_the_line_nor_the_models(lib, monkeypatch):
    lib, m = lib
    calls, past = [], P.Past(lib, lambda t: None)
    monkeypatch.setattr(M, "DAILY", {"master": fake_model(calls, "master", {"AUSDT": 1.0, "BUSDT": 2.0})})
    none = dict.fromkeys(("mean", "entered", "closed", "won", "fall"), 0)
    monkeypatch.setattr(P, "summary", lambda trades, cap, parts: none | {"net": cap / 10, "capital": cap})
    a, b, now = P.name(END - 20 * DAY), P.name(END - 10 * DAY), END + BAR
    m.end = now
    one = past.run(a, b, SET, now)
    assert len(calls) == 11 and not one["open"] and one["work"]["days"] == 11 and one["work"]["pieces"] and m.news()
    assert past.run(a, b, SET, now + 9 * DAY) == one               # it is over: later it is still the same
    past.near = {}
    two = past.run(a, b, SET | {"capital": 700.0}, now)
    assert two["net"] == 70 and two["work"] == {"pieces": 0, "days": 0} and len(calls) == 11 and not m.news()
    assert past.result()["key"] == two["key"] and past.result(one["key"]) == one and past.result()["key"] == one["key"]
    assert [t["capital"] for t in lib.store.tests()] == [SET["capital"], 700.0]
    past.run(a, P.name(END - 8 * DAY), SET, now)                   # two days more: only they are judged
    assert len(calls) == 13 and set(m.news()) == {"fees"}
    still = past.run(a, P.name(END - DAY), SET, now)
    m.end = now + BAR
    more = past.run(a, P.name(END - DAY), SET, now + BAR)
    assert still["open"] and more["end"] == still["end"] + BAR and more["work"]["days"] == 0 and len(lib.store.tests()) == 4


def test_what_earlier_versions_kept_is_taken_over_and_then_removed(tmp_path, monkeypatch):
    m, old = Exchange(monkeypatch), tmp_path / "past"
    old.mkdir()
    t = np.arange(END - 30 * DAY, END, BAR)
    r = np.c_[t, np.ones((len(t), 4)), np.full(len(t), 5.0)]
    np.savez(old / "candles.npz", since=int(t[0]), coins=np.array(["OLDUSDT", "NEWUSDT"]), size=[len(r)] * 2, rows=np.r_[r, r])
    np.savez(tmp_path / "candles.npz", since=int(t[60]), coins=np.array(["OLDUSDT"]), size=[len(r) - 60], rows=r[60:])
    (tmp_path / "panel-candles.npz").write_bytes(b"cut")
    np.savez(old / "funding.npz", days=[END - DAY], coin=np.array(["OLDUSDT"]), t=[END - DAY + 5], rate=[.01])
    rows = [row("AUSDT", .25, risk=None), row("BUSDT", .75)]
    (old / "day-2026-11-20.json").write_text(json.dumps({"day": "2026-11-20", "models": list(M.DAILY), "coins": rows}))
    (old / "day-2026-11-19.json").write_text(json.dumps({"day": "2026-11-19", "coins": rows}))      # of a far older version
    (old / "panel-2026-11-20.json").write_text(json.dumps([{"day": "x", "start": END - DAY, "coins": [{"coin": "AUSDT", "weight": .1}]}]))
    (tmp_path / "state-paper.json").write_text("{}")
    lib = L.Library(tmp_path, m)
    assert sorted(f.name for f in tmp_path.iterdir() if "data.db" not in f.name) == ["state-paper.json"]
    old = [r | {"at": {n: v for n, v in r["at"].items() if n != "many"}} for r in rows]    # the old MANY is not the new one
    assert lib.day(P.ms("2026-11-20"))["coins"] == old and not lib.day(P.ms("2026-11-19")) and lib.latest()["day"] == "2026-11-20"
    assert lib.looked(M.TIMED["panel8"])["coins"] == [{"coin": "AUSDT", "weight": .1}]
    assert lib.store.fees(0, END)["OLDUSDT"] == [[END - DAY + 5, .01]]
    C.rules(lib.store, m)
    m.news()
    assert lib.prices(int(t[0]), END, {"OLDUSDT", "NEWUSDT"}) == 0 and not m.news()
    assert L.Library(tmp_path, m).latest()["coins"] == old


def test_a_chart_comes_from_the_store_and_only_its_end_from_the_exchange(lib):
    lib, m = lib
    lib.prices(END - 30 * DAY, END, {"OLDUSDT"})
    m.news()
    assert len(lib.chart("OLDUSDT", END - 9 * DAY, END)) == 54 and not m.news()
    m.end = END + 2 * BAR
    assert len(lib.chart("OLDUSDT", END - 9 * DAY, END + 2 * BAR)) == 56 and m.news() == ["OLDUSDT"]
    m.cut = 1
    m.asked = ["x"]
    assert len(lib.chart("OLDUSDT", END - 9 * DAY, END + 2 * BAR)) == 54          # without a line: what is there
