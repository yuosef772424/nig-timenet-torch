"""Four-hour candles of every USDT perpetual, kept on the phone and brought up to date once a day."""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .exchange import Api, Refused, Unknown

BAR, DAY, KEEP = 4 * 3600_000, 86400_000, 225
NOT_COINS = {"USDCUSDT", "BTCDOMUSDT", "COPPERUSDT"}


class Candles:
    def __init__(self, file: Path):
        self.file, self.rows = file, {}
        if file.exists():
            try:
                z = np.load(file)
                at = np.r_[0, np.cumsum(z["size"])]
                rows = z["rows"]                                   # once: every look into the file reads all of it again
                self.rows = {str(c): rows[a:b] for c, a, b in zip(z["coins"], at[:-1], at[1:], strict=True)}
            except (OSError, ValueError, KeyError, EOFError):      # a cut file: fetch again
                self.rows = {}

    def save(self) -> None:
        tmp = self.file.with_suffix(".tmp.npz")
        np.savez(tmp, coins=np.array(list(self.rows)), size=np.array([len(r) for r in self.rows.values()]),
                 rows=np.concatenate(list(self.rows.values())))
        tmp.replace(self.file)

    def update(self, api: Api, end: int, say=lambda done, of: None) -> int:
        """Candles that closed by ``end`` (ms, a UTC midnight). Returns how many trading coins lack the last one."""
        first = end - KEEP * DAY
        coins = [c for c in api.rules() if re.fullmatch(r"[A-Z0-9]+USDT", c) and c not in NOT_COINS]

        def one(c: str) -> None:
            old = self.rows.get(c, np.empty((0, 6)))
            old = old[old[:, 0] >= first]
            start, got = int(old[-1, 0]) + BAR if len(old) else first, [old]
            while start < end:
                few = (end - start) // BAR < 99
                k = api.get("/fapi/v1/klines", symbol=c, interval="4h", startTime=start, endTime=end - 1, limit=99 if few else 499)
                if not k:
                    break
                got.append(np.array([[float(r[i]) for i in (0, 1, 2, 3, 4, 7)] for r in k]))
                start = int(k[-1][0]) + BAR
                if len(k) < (99 if few else 499):
                    break
            self.rows[c] = np.concatenate(got)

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
        self.save()
        return int(sum(c not in self.rows or self.rows[c][-1, 0] < end - BAR for c in coins))

    def daily(self, end: int, funding: list[dict]) -> tuple[dict, np.ndarray, list[str]]:
        """The engine's matrices; row ``d`` is known at 00:00 UTC of ``days[d]``, the last one is ``end``."""
        first, coins = end - KEEP * DAY, sorted(self.rows)
        g = np.full((KEEP * 6, len(coins), 5), np.nan)
        for j, c in enumerate(coins):
            r = self.rows[c]
            r = r[(r[:, 0] >= first) & (r[:, 0] < end) & (r[:, 5] > 0)]
            g[((r[:, 0] - first) // BAR).astype(int), j] = r[:, 1:]
        g = g.reshape(KEEP, 6, len(coins), 5)
        o, h, lo, c, v = np.moveaxis(g, 3, 0)
        m = {"o": o[:, 0], "h": h.max(1), "l": lo.min(1), "c": c[:, 5], "qv": v.sum(1), "vwap": v.sum(1) / (v / ((h + lo + c) / 3)).sum(1)}
        whole = np.isfinite(g).all((1, 3))
        m = {k: np.where(whole, a, np.nan) for k, a in m.items()}
        days = np.datetime64(first + DAY, "ms").astype("datetime64[D]") + np.arange(KEEP)
        m["fund"], at = np.zeros(m["c"].shape), {c: j for j, c in enumerate(coins)}
        for f in funding:
            t = round(int(f["fundingTime"]) / 3600_000) * 3600_000 - BAR   # row d: paid from 04:00 of d to 04:00 of the next day
            d = (t - first) // DAY - 1
            if f["symbol"] in at and 0 <= d < KEEP:
                m["fund"][d, at[f["symbol"]]] += float(f["fundingRate"])
        return m, days, coins


def funding(api: Api, end: int) -> list[dict]:
    """The funding of all coins over the ten days before ``end``."""
    out, seen, start = [], set(), end - 10 * DAY
    while True:
        got = api.get("/fapi/v1/fundingRate", startTime=start, endTime=end, limit=1000)
        new = [f for f in got if (f["symbol"], f["fundingTime"]) not in seen]
        seen |= {(f["symbol"], f["fundingTime"]) for f in new}
        out += new
        if len(got) < 1000 or not new:
            return out
        start = int(got[-1]["fundingTime"])
