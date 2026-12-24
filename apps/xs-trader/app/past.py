"""What the desk would have done on past days: the frozen model on each of them with the candles known by then, the desk's own
sizes (``sizing.py``), and what became of every trade.

The accounting is that of the research (``lab/xs/xs_pick.py``): entry at the open of the 04:00 UTC candle, the target when a
four-hour candle touched it, else the open five days later; 0.08 % of cost at each end (fees and slippage) and the funding."""
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import engine as E
from . import older as O
from .candles import BAR, DAY, KEEP, Candles, funding
from .exchange import Api
from .sizing import SPAN, STRATEGIES, TIMING, choose, size, table

FIRST = "2026-07-01"                                               # the models learned from days before: a test there flatters
LONGEST, COST = 180, 0.0008


def ms(day: str) -> int:
    return int(np.datetime64(day, "ms").astype(np.int64))


def name(t: int) -> str:
    return str(np.datetime64(int(t), "ms").astype("datetime64[D]"))


def moment(t: int) -> str:
    return str(np.datetime64(int(t), "ms").astype("datetime64[m]")).replace("T", " ")


class Fees:
    """The funding every coin paid, kept by whole days."""

    def __init__(self, file: Path):
        self.file, self.days, self.rows = file, set(), []
        if file.exists():
            try:
                z = np.load(file)
                self.days = set(z["days"].tolist())
                self.rows = list(zip(z["coin"].tolist(), z["t"].tolist(), z["rate"].tolist(), strict=True))
            except (OSError, ValueError, KeyError, EOFError):
                self.days, self.rows = set(), []

    def update(self, api: Api, first: int, end: int, say) -> None:
        todo = [d for d in range(first, end, DAY) if d not in self.days]
        whole = end // DAY * DAY

        def one(d: int) -> list:
            time.sleep(1.5 if len(todo) > 60 else 0)               # 500 requests in five minutes are allowed
            return [(f["symbol"], int(f["fundingTime"]), float(f["fundingRate"])) for f in funding(api, min(d + DAY, end) - 1, d)]

        with ThreadPoolExecutor(3) as ex:
            got = []
            for n, r in enumerate(ex.map(one, todo)):
                got += r
                say(f"جلب رسوم التمويل {n + 1} من {len(todo)} يومًا")
        done = [r for r in got if r[1] < whole]
        self.days |= {d for d in todo if d < whole}
        keep = [*self.rows, *done]
        c, t, v = zip(*keep, strict=True) if keep else ((), (), ())
        tmp = self.file.with_suffix(".tmp.npz")
        np.savez(tmp, days=np.array(sorted(self.days), np.int64), coin=np.array(c, "U24"), t=np.array(t, np.int64), rate=np.array(v, float))
        tmp.replace(self.file)
        self.rows = [*self.rows, *got]


def outcome(rows: np.ndarray, fees: tuple[np.ndarray, np.ndarray], side: int, atr: float, start: int, end: int,
            hold: int = E.HOLD * DAY) -> dict | None:
    """One trade entered at ``start`` whatever its size. ``rows``: the coin's traded candles that closed by ``end``. None: no
    price then. ``marks``: the net result so far, each day at 04:00. ``hold``: how long; ``atr`` 0: without a target."""
    i = int(np.searchsorted(rows[:, 0], start))
    if i == len(rows) or rows[i, 0] != start:
        return None
    entry, due = rows[i, 1], start + hold
    path, target = rows[i:int(np.searchsorted(rows[:, 0], due))], rows[i, 1] + side * E.TARGET * atr if atr else 0.0
    hit = np.flatnonzero(path[:, 2] >= target if side > 0 else path[:, 3] <= target) if atr else ()
    if len(hit):
        out, price, why = int(path[hit[0], 0]) + BAR, target, "target"
    elif due > end:
        out, price, why = end, path[-1, 4], "open"
    else:
        j = i + len(path)
        there = j < len(rows) and rows[j, 0] == due
        out, price, why = due, rows[j, 1] if there else path[-1, 4], "time"

    def net(p: float, t: int) -> tuple[float, float]:
        a, b = np.searchsorted(fees[0], (start, t), side="right")
        paid = side * float(fees[1][a:b].sum())
        return side * (p / entry - 1) - 2 * COST - paid, paid

    marks = []
    for t in range(start + DAY, out, DAY):
        j = int(np.searchsorted(rows[:, 0], t))
        marks.append([t, net(rows[j, 1] if j < len(rows) and rows[j, 0] == t else rows[j - 1, 4], t)[0]])
    pct, paid = net(price, out)
    return {"entry": entry, "target": target, "exit": price, "opened": start, "closed": out, "due": due, "reason": why, "net": pct,
            "funding": paid, "marks": [*marks, [out, pct]]}


def replay(days: list[dict], box: dict[str, np.ndarray], fees: list[tuple], rules: dict, set_: dict, end: int) -> dict:
    """The desk on past days: ``days`` as ``signals`` gives them, oldest first."""
    paid = {}
    for c, t, v in fees:
        paid.setdefault(c, []).append((round(t / 3600_000) * 3600_000, v))
    paid = {c: tuple(np.array(x) for x in zip(*sorted(v), strict=True)) for c, v in paid.items()}
    none, traded = (np.empty(0), np.empty(0)), {}
    cap, trades, live, timed = set_["capital"], [], [], set_["strategy"] == TIMING
    parts = SPAN if timed else E.HOLD
    for s in days:
        start, day, quotes, got = s["start"] if timed else ms(s["day"]) + BAR, s["day"], {}, {}
        offer = {r["coin"]: r for r in (s["coins"] if timed else choose(s["coins"], set_["strategy"])) if r["weight"]}
        for c, r in offer.items():
            if c not in traded:
                x = box.get(c, np.empty((0, 6)))
                traded[c] = x[(x[:, 5] > 0) & (x[:, 0] + BAR <= end)]
            got[c] = outcome(traded[c], paid.get(c, none), 1 if r["weight"] > 0 else -1, r["atr"], start, end,
                             SPAN * BAR if timed else E.HOLD * DAY)
            if got[c]:
                quotes[c] = (got[c]["entry"],) * 2
        live = [x for x in live if x["closed"] > start]
        lots = [{"coin": x["coin"], "day": x["day"], "side": x["side"], "usdt": x["usdt"], "used": x["usdt"]} for x in live]
        for r in size(offer, list(offer), day, cap, lots, quotes, rules, set_)["rows"] if quotes else []:
            c = r["coin"]
            if got[c]:
                trades.append({"day": day, "coin": c, "side": r["side"], "usdt": 0.0 if r["why"] else r["usdt"], "why": r["why"],
                               "weight": abs(offer[c]["weight"]), "by": offer[c]["by"], **got[c]})
                live += trades[-1:] if not r["why"] else []
    return {"trades": trades, **summary(trades, cap, parts)}


def summary(trades: list[dict], cap: float, parts: int = E.HOLD) -> dict:
    """The result by day in USDT, and what is worth knowing about the trades that were entered."""
    mine = [x for x in trades if x["usdt"]]
    times = sorted({t for x in mine for t, _ in x["marks"]} | {x["opened"] for x in mine})
    times = [t for t in times if t % DAY == BAR or t == times[-1]]
    curve, at = np.zeros(len(times)), np.array(times)
    for x in mine:
        t, v = np.array(x["marks"]).T
        k = np.searchsorted(t, at, side="right") - 1               # a trade closed between two days counts from its close on
        curve += np.where(at <= x["opened"], 0, np.where(k < 0, 0, v[np.maximum(k, 0)])) * x["usdt"]
    own = cap + np.r_[0, curve]
    top = np.maximum.accumulate(own)
    whole = [x for x in mine if x["reason"] != "open"]
    pay = [x["usdt"] * x["net"] for x in mine]
    each = {n: [x for x in mine if x["side"] > 0 and n in x["by"]] for n in STRATEGIES["nominees"]}
    won, lost = ([x["net"] * 100 for x in whole if (x["net"] > 0) == w] for w in (True, False))
    return {"capital": cap, "curve": [[int(t), round(float(v), 4)] for t, v in zip(times, curve, strict=True)], "net": sum(pay),
            "entered": len(mine), "closed": len(whole), "won": len(won), "target": sum(x["reason"] == "target" for x in whole),
            "win": float(np.mean(won)) if won else 0.0, "loss": float(np.mean(lost)) if lost else 0.0,
            **{k: sum(p for p, x in zip(pay, mine, strict=True) if x["side"] == q) for k, q in (("buy", 1), ("sell", -1))},
            "by": {n: {"n": len(v), "won": int(sum(x["net"] > 0 for x in v)), "pct": float(np.mean([x["net"] for x in v])) * 100,
                       "usdt": float(sum(x["net"] * x["usdt"] for x in v))} for n, v in each.items() if v},
            "cost": sum(2 * COST * x["usdt"] for x in mine), "funding": sum(x["funding"] * x["usdt"] for x in mine),
            "fall": float(((top - own) / top).max() * 100), "model": sum(x["weight"] / parts * x["net"] for x in trades) * 100}


class Past:
    def __init__(self, home: Path, api: Api, say):
        self.home, self.api, self.say, self.lock = home / "past", api, say, threading.Lock()
        self.home.mkdir(parents=True, exist_ok=True)

    def signals(self, days: list[str], box: Candles, fees: Fees) -> list[dict]:
        """What the models propose on each of ``days``; a day is judged once and kept (again if only MASTER had judged it)."""
        def file(d: str) -> Path:
            return self.home / f"day-{d}.json"

        def kept(d: str) -> dict | None:
            s = json.loads(file(d).read_text()) if file(d).exists() else {}
            return s if "models" in s else None

        todo = [d for d in days if not kept(d)]
        if todo:
            end = ms(todo[-1])
            keep = KEEP + (end - ms(todo[0])) // DAY
            paid = [{"symbol": c, "fundingTime": t, "fundingRate": v} for c, t, v in fees.rows if t < end]
            m, when, coins = box.daily(end, paid, keep)
            net, old = E.load_model(), O.load()
            for n, d in enumerate(todo):
                self.say(f"تشغيل النماذج على يوم {n + 1} من {len(todo)}")
                p = E.predict(m, when, coins, net, int(np.flatnonzero(when == np.datetime64(d))[0]))
                s = {"day": d, "models": 3, "coins": table(p, coins, O.standing(box.rows, ms(d), BAR, old), every=False)}
                tmp = file(d).with_suffix(".tmp")
                tmp.write_text(json.dumps(s))
                tmp.replace(file(d))
        return [kept(d) for d in days]

    def timings(self, a: int, b: int, end: int, box: Candles) -> list[dict]:
        """PANEL's own rule every four hours from the day ``a`` to the day ``b``; a whole day is judged once and kept."""
        out, net, days = [], O.load(), range(a, b + 1, DAY)
        for n, d in enumerate(days):
            f = self.home / f"panel-{name(d)}.json"
            if f.exists():
                out += json.loads(f.read_text())
                continue
            self.say(f"تشغيل PANEL على يوم {n + 1} من {len(days)}")
            got = [{"day": moment(t), "start": t,
                    "coins": [r for r in O.timing(box.rows, t, BAR, net)[0] if r["weight"]]}
                   for t in range(d, d + DAY, BAR) if t + BAR <= end]
            if len(got) == DAY // BAR:
                tmp = f.with_suffix(".tmp")
                tmp.write_text(json.dumps(got))
                tmp.replace(f)
            out += got
        return out

    def run(self, first: str, last: str, set_: dict, now: int) -> dict:
        if set_["strategy"] == TIMING:
            return self.run_timing(first, last, set_, now)
        end = now // BAR * BAR
        a, b = check(first, last, now)
        box, own = Candles(self.home / "candles.npz"), self.home.parent / "candles.npz"
        if not box.rows and own.exists():
            box = Candles(own)                                     # most of it has been fetched already
            box.file = self.home / "candles.npz"
        missing = box.update(self.api, end, lambda n, of: self.say(f"جلب أسعار العملات {n} من {of}"), first=a - KEEP * DAY)
        if missing > 25:
            raise ValueError(f"{missing} عملة بلا آخر شمعة. حاول بعد دقائق")
        fees = Fees(self.home / "funding.npz")
        fees.update(self.api, a - 10 * DAY, end, self.say)
        days = self.signals([name(d) for d in range(a, b + 1, DAY)], box, fees)
        return self.finish(days, box, fees, set_, (first, last, a, end, now))

    def run_timing(self, first: str, last: str, set_: dict, now: int) -> dict:
        end = now // BAR * BAR
        a, b = check(first, last, now)
        box, fees = Candles(self.home / "panel-candles.npz"), Fees(self.home / "funding.npz")
        box.update(self.api, end, lambda n, of: self.say(f"جلب أسعار العملات {n} من {of}"), first=a - 24 * DAY, only=set(O.load()[1]))
        fees.update(self.api, a, end, self.say)
        return self.finish(self.timings(a, b, end, box), box, fees, set_, (first, last, a, end, now))

    def finish(self, days: list[dict], box: Candles, fees: Fees, set_: dict, span: tuple) -> dict:
        first, last, a, end, now = span
        self.say("حساب نتيجة كل صفقة")
        out = replay(days, box.rows, fees.rows, self.api.rules(every=True), set_, end)
        x = box.rows.get("BTCUSDT", np.empty((0, 6)))
        x = x[(x[:, 0] >= a + BAR) & (x[:, 0] < end)]
        out |= {"btc": float(x[-1, 4] / x[0, 1] - 1) * 100 if len(x) else None, "strategy": set_["strategy"]}
        out |= {"first": first, "last": last, "made": now, "end": end, "limit": set_["stop_fall_pct"]}
        tmp = self.home / "result.tmp"
        tmp.write_text(json.dumps(out, ensure_ascii=False))
        tmp.replace(self.home / "result.json")
        return out

    def result(self) -> dict | None:
        f = self.home / "result.json"
        return json.loads(f.read_text()) if f.exists() else None


def check(first: str, last: str, now: int) -> tuple[int, int]:
    if not all(re.fullmatch(r"\d{4}-\d\d-\d\d", d) for d in (first, last)):
        raise ValueError("تاريخ غير صحيح")
    a, b, latest = ms(first), ms(last), (now - 2 * BAR) // DAY * DAY   # its first candle has closed
    if a < ms(FIRST):
        raise ValueError(f"أول يوم مسموح {FIRST}: قبله تدرّب النموذج على الأسعار نفسها، فتظهر أرباح غير حقيقية")
    if b > latest or a > b:
        raise ValueError(f"اختر يومين بالترتيب، وآخر يوم ممكن {name(latest)}")
    if a < now // DAY * DAY - LONGEST * DAY:
        raise ValueError(f"أقصى رجوع {LONGEST} يومًا")
    return a, b
