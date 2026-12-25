"""What the desk would have done on past days: the frozen model on each of them with the candles known by then, the desk's own
sizes (``sizing.py``), and what became of every trade.

The accounting is that of the research (``lab/xs/xs_pick.py``): entry at the open of the 04:00 UTC candle, the target when a
four-hour candle touched it, else the open five days later; 0.08 % of cost at each end (fees and slippage) and the funding."""
import hashlib
import json
import re
from collections.abc import Callable, Iterable

import numpy as np

from . import engine as E
from . import models as M
from .candles import BAR, DAY
from .candles import rules as exchange_rules
from .library import Library
from .sizing import CHOICE, choose, size

FIRST = "2026-07-01"                                               # the models learned from days before: a test there flatters
LONGEST, COST, MANY = 366, 0.0008, 6000                            # from so many trades on, those not entered are not kept
NEAR = 40_000                                                      # so many offered trades of the last test stay in memory
RULE_REV = 1                                                       # to be raised when the accounting changes: no kept result is used then
USED = ("capital", "fixed_usdt", "max_trade_pct", "max_gross", "slip_pct", "stop_fall_pct", "small", "small_gross")


def ms(day: str) -> int:
    return int(np.datetime64(day, "ms").astype(np.int64))


def name(t: int) -> str:
    return str(np.datetime64(int(t), "ms").astype("datetime64[D]"))


def moment(t: int) -> str:
    return str(np.datetime64(int(t), "ms").astype("datetime64[m]")).replace("T", " ")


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


class Market:
    """What became of any trade that could have been entered; each is worked out once, whichever model asks."""

    def __init__(self, box: dict[str, np.ndarray], fees: dict[str, list], end: int):
        self.paid = {c: tuple(np.array(x) for x in zip(*sorted((round(t / 3600_000) * 3600_000, r) for t, r in v), strict=True))
                     for c, v in fees.items()}
        self.box, self.end, self.traded, self.done = box, end, {}, {}

    def trade(self, coin: str, side: int, atr: float, start: int, hold: int) -> dict | None:
        key = coin, side, start, hold
        if coin not in self.traded:
            x = self.box.get(coin, np.empty((0, 6)))
            self.traded[coin] = x[(x[:, 5] > 0) & (x[:, 0] + BAR <= self.end)]
        if key not in self.done:
            fees = self.paid.get(coin, (np.empty(0), np.empty(0)))
            self.done[key] = outcome(self.traded[coin], fees, side, atr, start, self.end, hold)
        return self.done[key]


class Replay:
    """The desk on past days with the choice in ``set_``, a day (or for a model with its own timing a candle) at a time, oldest first."""

    def __init__(self, market: Market, rules: dict, set_: dict):
        self.market, self.rules, self.set, self.trades, self.live = market, rules, set_, [], []
        self.timed = M.TIMED.get(set_["model"])

    def step(self, day: str, start: int, offer: dict[str, dict]) -> None:
        set_, timed, trades, quotes, got = self.set, self.timed, self.trades, {}, {}
        for c, r in offer.items():
            got[c] = self.market.trade(c, 1 if r["weight"] > 0 else -1, r["atr"], start, timed.span * BAR if timed else E.HOLD * DAY)
            if got[c]:
                quotes[c] = (got[c]["entry"],) * 2
        self.live = [x for x in self.live if x["closed"] > start]
        lots = [{"coin": x["coin"], "day": x["day"], "side": x["side"], "usdt": x["usdt"], "used": x["usdt"]} for x in self.live]
        for r in size(offer, list(offer), day, set_["capital"], lots, quotes, self.rules, set_)["rows"] if quotes else []:
            c = r["coin"]
            if got[c]:
                trades.append({"day": day, "coin": c, "side": r["side"], "usdt": 0.0 if r["why"] else r["usdt"], "why": r["why"],
                               "weight": abs(offer[c]["weight"]), "by": offer[c]["by"], **got[c]})
                self.live += trades[-1:] if not r["why"] else []

    def result(self) -> dict:
        return {"trades": self.trades, **summary(self.trades, self.set["capital"], self.timed.span if self.timed else E.HOLD)}


def offered(s: dict, model: str, side: str, share: float) -> tuple[str, int, dict[str, dict]]:
    """The day, the moment of the entry, and the coins the choice trades: ``s`` as the library's ``day`` or ``looked`` gives it."""
    timed = model in M.TIMED
    return (s["day"], s["entry"], {r["coin"]: r for r in (s["coins"] if timed else choose(s["coins"], model, side, share)) if r["weight"]})


def replay(days: list[dict], market: Market, rules: dict, set_: dict) -> dict:
    out = Replay(market, rules, set_)
    for s in days:
        out.step(*offered(s, *(set_[k] for k in CHOICE)))
    return out.result()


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
    each = {n: [x for x in mine if n in x["by"]] for n in M.DAILY}
    won, lost = ([x["net"] * 100 for x in whole if (x["net"] > 0) == w] for w in (True, False))
    return {"capital": cap, "curve": [[int(t), round(float(v), 4)] for t, v in zip(times, curve, strict=True)], "net": sum(pay),
            "entered": len(mine), "closed": len(whole), "won": len(won), "target": sum(x["reason"] == "target" for x in whole),
            "mean": float(np.mean([x["net"] for x in mine])) * 100 if mine else 0.0,
            "win": float(np.mean(won)) if won else 0.0, "loss": float(np.mean(lost)) if lost else 0.0,
            **{k: sum(p for p, x in zip(pay, mine, strict=True) if x["side"] == q) for k, q in (("buy", 1), ("sell", -1))},
            "by": {n: {"n": len(v), "won": int(sum(x["net"] > 0 for x in v)), "pct": float(np.mean([x["net"] for x in v])) * 100,
                       "usdt": float(sum(x["net"] * x["usdt"] for x in v))} for n, v in each.items() if v},
            "cost": sum(2 * COST * x["usdt"] for x in mine), "funding": sum(x["funding"] * x["usdt"] for x in mine),
            "fall": float(((top - own) / top).max() * 100), "whole": sum(x["weight"] / parts * x["net"] for x in trades) * 100}


class Past:
    """Past tests. A test that was made is not made again: the same days, choice and amounts give the kept result, and one whose last trades
    were still open is brought up to date. For anything else only what the library lacks is fetched and computed."""

    def __init__(self, library: Library, say: Callable[[str], None]):
        self.lib, self.say, self.near = library, say, {}

    def key(self, first: str, last: str, set_: dict) -> str:
        kinds = [M.version(set_["model"])] if set_["model"] in M.TIMED else list(self.lib.kinds().items())
        how = [first, last, RULE_REV, kinds, [set_[k] for k in (*CHOICE, *USED)]]
        return hashlib.sha256(json.dumps(how).encode()).hexdigest()[:16]

    def run(self, first: str, last: str, set_: dict, now: int) -> dict:
        a, b = check(first, last, now)
        model = M.TIMED.get(set_["model"])
        over = b + DAY + model.span * BAR if model else b + BAR + E.HOLD * DAY + BAR   # by then every trade is closed and its price known
        end, key = min(now // BAR * BAR, over), self.key(first, last, set_)
        kept = self.lib.store.test(key)
        if kept and kept["end"] == end:
            self.lib.store.seen(key)
            return kept
        before = dict(self.lib.work)
        if model:
            times = [t for t in range(a, b + DAY, BAR) if t + BAR <= end]
            self.lib.look(model, times, most=len(model.coins()))
            self.lib.prices(a, end, model.coins())
        else:
            times = list(range(a, b + 1, DAY))
            self.lib.judge(times)
            missing = self.lib.prices(a, end)
            if missing > 25:
                raise ValueError(f"{missing} عملة بلا آخر شمعة. حاول بعد دقائق")
        self.lib.fees(a, end)
        self.say("حساب نتيجة كل صفقة")
        store = self.lib.store
        rules = exchange_rules(store, self.lib.api)
        names = [set_["model"]] if model else list(dict.fromkeys([set_["model"], *M.DAILY]))   # every daily model on the same days
        market, offers = self.offers(times, end, names, set_["side"], set_["share"])
        runs = {n: Replay(market, rules, set_ | {"model": n}) for n in names}
        for one in offers:
            for n, r in runs.items():
                r.step(*one[n])
        each = {n: r.result() for n, r in runs.items()}
        out = each[set_["model"]]
        out["trades"] = [{k: v for k, v in x.items() if k != "marks"} for x in out["trades"] if x["usdt"] or len(out["trades"]) < MANY]
        if not model:
            out["compare"] = {n: {k: each[n][k] for k in ("net", "entered", "closed", "won", "fall", "mean")} for n in M.DAILY}
        x = market.box.get("BTCUSDT", np.empty((0, 6)))
        x = x[x[:, 0] >= a + BAR]
        out |= {"btc": float(x[-1, 4] / x[0, 1] - 1) * 100 if len(x) else None} | {k: set_[k] for k in CHOICE}
        out |= {"first": first, "last": last, "made": now, "end": end, "open": end < over, "limit": set_["stop_fall_pct"], "key": key,
                "work": {k: v - before[k] for k, v in self.lib.work.items()}}
        store.keep_test(key, {k: out[k] for k in ("first", "last", *CHOICE, "capital", "net", "open")}, out)
        return out

    def offers(self, times: list[int], end: int, names: list[str], side: str, share: float) -> tuple[Market, Iterable[dict]]:
        """What each model offers at each moment, and the market it meets. The last ones stay in memory, if they are not too many: another
        capital or another size of a trade needs nothing else."""
        model, store = M.TIMED.get(names[0]), self.lib.store
        key = times[0], times[-1], end, sorted((n, M.version(n)) for n in names), side, share
        if self.near.get("key") == key:
            return self.near["market"], self.near["offers"]
        self.near = {}
        market = Market(store.candles(times[0], end, model.coins() if model else None), store.fees(times[0], end), end)

        def fresh() -> Iterable[dict]:
            kept, n = [], 0
            for t in times:
                s = self.lib.looked(model, t) if model else self.lib.day(t)
                one = {m: offered(s, m, side, share) for m in names}
                n += sum(len(v[2]) for v in one.values())
                if n < NEAR:
                    kept.append(one)
                yield one
            if n < NEAR:
                self.near = {"key": key, "market": market, "offers": kept}
        return market, fresh()

    def result(self, key: str = "") -> dict | None:
        """A kept test, or the last one that was looked at."""
        if key:
            self.lib.store.seen(key)
        return self.lib.store.test(key)


def check(first: str, last: str, now: int) -> tuple[int, int]:
    if not all(re.fullmatch(r"\d{4}-\d\d-\d\d", d) for d in (first, last)):
        raise ValueError("تاريخ غير صحيح")
    a, b, latest = ms(first), ms(last), (now - 2 * BAR) // DAY * DAY   # its first candle has closed
    if a < ms(FIRST):
        raise ValueError(f"أول يوم مسموح {FIRST}: قبله تدرّب النموذج على الأسعار نفسها، فتظهر أرباح غير حقيقية")
    if b > latest or a > b:
        raise ValueError(f"اختر يومين بالترتيب، وآخر يوم ممكن {name(latest)}")
    if b - a >= LONGEST * DAY:
        raise ValueError(f"أطول مدة {LONGEST} يومًا")
    return a, b
