"""Four-hour candles of every USDT perpetual, kept on the phone and brought up to date once a day."""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .exchange import Api, Refused, Unknown

BAR, DAY, KEEP, MOST = 4 * 3600_000, 86400_000, 225, 410
NOT_COINS = {"USDCUSDT", "BTCDOMUSDT", "COPPERUSDT"}


class Candles:
    def __init__(self, file: Path):
        self.file, self.rows, self.since = file, {}, 0             # ``since``: every coin's candles are whole from here on
        if file.exists():
            try:
                z = np.load(file)
                at = np.r_[0, np.cumsum(z["size"])]
                rows = z["rows"]                                   # once: every look into the file reads all of it again
                self.rows = {str(c): rows[a:b] for c, a, b in zip(z["coins"], at[:-1], at[1:], strict=True)}
                self.since = int(z["since"]) if "since" in z else int(min(r[0, 0] for r in self.rows.values() if len(r)))
            except (OSError, ValueError, KeyError, EOFError):      # a cut file: fetch again
                self.rows = {}

    def save(self) -> None:
        tmp = self.file.with_suffix(".tmp.npz")
        np.savez(tmp, since=self.since, coins=np.array(list(self.rows)), size=np.array([len(r) for r in self.rows.values()]),
                 rows=np.concatenate(list(self.rows.values())))
        tmp.replace(self.file)

    def update(self, api: Api, end: int, say=lambda done, of: None, first: int = 0,
               only: set[str] | None = None, keep: int = KEEP) -> int:
        """Candles that closed by ``end`` (ms, the end of a candle). Returns how many trading coins lack the last one.
        ``first``: from here on, also the coins that have stopped trading (for past days); 0: the last ``keep`` days.
        ``only``: these coins alone."""
        past, had = first > 0, self.since or end
        first = max(min(first, had), end - MOST * DAY) if past else end - keep * DAY
        listed = {c: r["live"] for c, r in api.rules(past).items() if re.fullmatch(r"[A-Z0-9]+USDT", c) and c not in NOT_COINS
                  and (only is None or c in only)}
        coins = list(listed)

        def one(c: str) -> None:
            old = self.rows.get(c, np.empty((0, 6)))
            old = old[old[:, 0] >= first]
            before = fetch(c, first, int(old[0, 0])) if len(old) and first < had else []
            self.rows[c] = np.concatenate([*before, old, *fetch(c, int(old[-1, 0]) + BAR if len(old) else first, end)])

        def fetch(c: str, start: int, stop: int) -> list:
            got = []
            while start < stop:
                n = 99 if (stop - start) // BAR < 99 else 499
                try:
                    k = api.get("/fapi/v1/klines", symbol=c, interval="4h", startTime=start, endTime=stop - 1, limit=n)
                except Refused as e:
                    if listed[c] or e.code in (-451, -1003, -429, -418):
                        raise
                    break                                          # announced, or gone for good: it has no candles to give
                if not k:
                    break
                got.append(np.array([[float(r[i]) for i in (0, 1, 2, 3, 4, 7)] for r in k]))
                start = int(k[-1][0]) + BAR
                if len(k) < n:
                    break
            return got

        with ThreadPoolExecutor(6) as ex:
            jobs = [ex.submit(one, c) for c in coins]
            try:
                for n, j in enumerate(jobs):
                    j.result()
                    say(n + 1, len(jobs))
            except (Refused, Unknown):
                ex.shutdown(cancel_futures=True)
                if self.rows:
                    self.save()                                    # what has come is kept: the next try goes on from here
                raise
        self.rows = {c: r[r[:, 0] >= first] for c, r in self.rows.items() if len(r) and r[-1, 0] >= first}
        self.since = first if not self.since or past else max(self.since, first)
        self.save()
        return int(sum(listed[c] and (c not in self.rows or self.rows[c][-1, 0] < end - BAR) for c in coins))

    def daily(self, end: int, funding: list[dict], keep: int = KEEP) -> tuple[dict, np.ndarray, list[str]]:
        """The engine's matrices; row ``d`` is known at 00:00 UTC of ``days[d]``, the last one is ``end``."""
        first, coins = end - keep * DAY, sorted(self.rows)
        g = np.full((keep * 6, len(coins), 5), np.nan)
        for j, c in enumerate(coins):
            r = self.rows[c]
            r = r[(r[:, 0] >= first) & (r[:, 0] < end) & (r[:, 5] > 0)]
            g[((r[:, 0] - first) // BAR).astype(int), j] = r[:, 1:]
        g = g.reshape(keep, 6, len(coins), 5)
        o, h, lo, c, v = np.moveaxis(g, 3, 0)
        m = {"o": o[:, 0], "h": h.max(1), "l": lo.min(1), "c": c[:, 5], "qv": v.sum(1), "vwap": v.sum(1) / (v / ((h + lo + c) / 3)).sum(1)}
        whole = np.isfinite(g).all((1, 3))
        m = {k: np.where(whole, a, np.nan) for k, a in m.items()}
        days = np.datetime64(first + DAY, "ms").astype("datetime64[D]") + np.arange(keep)
        m["fund"], at = np.zeros(m["c"].shape), {c: j for j, c in enumerate(coins)}
        for f in funding:
            t = round(int(f["fundingTime"]) / 3600_000) * 3600_000 - BAR   # row d: paid from 04:00 of d to 04:00 of the next day
            d = (t - first) // DAY - 1
            if f["symbol"] in at and 0 <= d < keep:
                m["fund"][d, at[f["symbol"]]] += float(f["fundingRate"])
        return m, days, coins


def funding(api: Api, end: int, start: int = 0) -> list[dict]:
    """The funding of all coins from ``start`` to ``end``; 0: over the ten days before ``end``."""
    out, seen, start = [], set(), start or end - 10 * DAY
    while True:
        got = api.get("/fapi/v1/fundingRate", startTime=start, endTime=end, limit=1000)
        new = [f for f in got if (f["symbol"], f["fundingTime"]) not in seen]
        seen |= {(f["symbol"], f["fundingTime"]) for f in new}
        out += new
        if len(got) < 1000 or not new:
            return out
        start = int(got[-1]["fundingTime"])
