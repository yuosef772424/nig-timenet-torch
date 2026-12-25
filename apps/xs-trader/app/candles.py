"""Four-hour candles and funding of every USDT perpetual: only what ``store`` lacks is asked of Binance."""
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .exchange import Api, Refused
from .store import BAR, DAY, GONE, Store

KEEP = 225                                                         # days of candles before a decision
NOT_COINS = {"USDCUSDT", "BTCDOMUSDT", "COPPERUSDT"}
HOUR, BATCH = 3600_000, 50
PAGES, SPAN = deque(maxlen=450), 300                               # Binance answers 500 funding requests in five minutes
GATE = threading.Lock()


def rules(store: Store, api: Api, since: int = 0) -> dict[str, dict]:
    """The exchange's coins and their rules, also of the coins that have stopped; asked again only if older than ``since``."""
    made, got = store.note("rules")
    if not got or made < since:
        made, got = int(time.time() * 1000), api.rules(True)
        store.keep_note("rules", got, made)
    return got


def update(store: Store, api: Api, a: int, b: int, say: Callable[[int, int], None] = lambda done, of: None,
           only: set[str] | None = None) -> tuple[int, int]:
    """Make every coin whole from ``a`` to ``b`` (ms, ends of candles); ``only``: these coins alone. Returns how many trading coins lack
    the last candle, and how many pieces had to be fetched. What is asked at the end goes on to the last closed
    candle: it is the same request, and the next one is saved."""
    top = max(b, int(time.time() * 1000) // BAR * BAR)

    def plan(coins: dict) -> tuple[dict[str, bool], list[tuple[str, int, int]]]:
        live = {c: r["live"] for c, r in coins.items() if re.fullmatch(r"[A-Z0-9]+USDT", c) and c not in NOT_COINS
                and (only is None or c in only)}
        spans, jobs = store.spans(), []
        for c in live:
            x, y = spans.get(c, (top, top))
            if live[c] and y == GONE:
                y = store.reopen(c)
            jobs += [(c, a, x)] * (a < x) + [(c, y, top)] * (y < b)
        return live, jobs

    live, jobs = plan(rules(store, api, b))
    if jobs and store.note("rules")[0] < time.time() * 1000 - HOUR:
        live, jobs = plan(rules(store, api, GONE))                 # a coin may have stopped since

    def one(c: str, start: int, stop: int) -> tuple[str, np.ndarray, int, int]:
        rows, t = [np.empty((0, 6))], start
        while t < stop:
            n = 99 if (stop - t) // BAR < 99 else 499
            try:
                k = api.get("/fapi/v1/klines", symbol=c, interval="4h", startTime=t, endTime=stop - 1, limit=n)
            except Refused as e:
                if live[c] or e.code in (-451, -1003, -429, -418):
                    raise
                break                                              # announced, or gone for good: it has no candles to give
            if k:
                rows.append(np.array([[float(r[i]) for i in (0, 1, 2, 3, 4, 7)] for r in k]))
                t = int(k[-1][0]) + BAR
            if len(k) < n:
                break
        if stop == top and t < top:                                # the last candle may come late: a trading coin is asked again
            stop = t if live[c] else GONE
        return c, np.concatenate(rows), start, stop

    done = []
    with ThreadPoolExecutor(6) as ex:
        try:
            for n, f in enumerate(as_completed([ex.submit(one, *j) for j in jobs])):
                done.append(f.result())
                say(n + 1, len(jobs))
                if len(done) == BATCH:
                    store.add(done)
                    done = []
        finally:                                                   # what has come is kept: the next try goes on from here
            ex.shutdown(cancel_futures=True)
            store.add(done)
    spans = store.spans()
    return sum(v and spans.get(c, (0, 0))[1] < b for c, v in live.items()), len(jobs)


def update_fees(store: Store, api: Api, a: int, b: int, say: Callable[[int, int], None] = lambda done, of: None) -> int:
    """Make the funding whole from the day of ``a`` to ``b``; returns how many days had to be fetched."""
    have = store.fees_until()
    todo = [d for d in range(a // DAY * DAY, b, DAY) if have.get(d, 0) < min(d + DAY, b)]

    def one(d: int) -> tuple[int, int, dict]:
        out, until = {}, min(d + DAY, b)
        for f in funding(api, until - 1, d):
            out.setdefault(f["symbol"], []).append([int(f["fundingTime"]), float(f["fundingRate"])])
        return d, until, out

    with ThreadPoolExecutor(3) as ex:
        try:
            for n, f in enumerate(as_completed([ex.submit(one, d) for d in todo])):
                store.add_fees([f.result()])
                say(n + 1, len(todo))
        finally:
            ex.shutdown(cancel_futures=True)
    return len(todo)


def daily(rows: dict[str, np.ndarray], end: int, paid: dict[str, list], keep: int = KEEP) -> tuple[dict, np.ndarray, list[str]]:
    """The engine's matrices; row ``d`` is known at 00:00 UTC of ``days[d]``, the last one is ``end``."""
    first, coins = end - keep * DAY, sorted(rows)
    g = np.full((keep * 6, len(coins), 5), np.nan)
    for j, c in enumerate(coins):
        r = rows[c]
        r = r[(r[:, 0] >= first) & (r[:, 0] < end) & (r[:, 5] > 0)]
        g[((r[:, 0] - first) // BAR).astype(int), j] = r[:, 1:]
    g = g.reshape(keep, 6, len(coins), 5)
    o, h, lo, c, v = np.moveaxis(g, 3, 0)
    m = {"o": o[:, 0], "h": h.max(1), "l": lo.min(1), "c": c[:, 5], "qv": v.sum(1), "vwap": v.sum(1) / (v / ((h + lo + c) / 3)).sum(1)}
    whole = np.isfinite(g).all((1, 3))
    m = {k: np.where(whole, a, np.nan) for k, a in m.items()}
    days = np.datetime64(first + DAY, "ms").astype("datetime64[D]") + np.arange(keep)
    m["fund"], at = np.zeros(m["c"].shape), {c: j for j, c in enumerate(coins)}
    for c in paid.keys() & at.keys():
        for t, rate in paid[c]:
            t = round(t / HOUR) * HOUR - BAR                       # row d: paid from 04:00 of d to 04:00 of the next day
            d = (t - first) // DAY - 1
            if 0 <= d < keep:
                m["fund"][d, at[c]] += rate
    return m, days, coins


def funding(api: Api, end: int, start: int) -> list[dict]:
    """The funding of all coins from ``start`` to ``end``."""
    out, seen = [], set()
    while True:
        with GATE:
            wait = PAGES[0] + SPAN - time.monotonic() if len(PAGES) == PAGES.maxlen else 0
            if wait > 0:
                time.sleep(wait)
            PAGES.append(time.monotonic())
        got = api.get("/fapi/v1/fundingRate", startTime=start, endTime=end, limit=1000)
        new = [f for f in got if (f["symbol"], f["fundingTime"]) not in seen]
        seen |= {(f["symbol"], f["fundingTime"]) for f in new}
        out += new
        if len(got) < 1000 or not new:
            return out
        start = int(got[-1]["fundingTime"])
