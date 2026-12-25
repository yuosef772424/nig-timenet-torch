"""The one way to prices and to what the models say: what ``store`` has is read, only the rest is fetched or computed, and it is kept.
Today's signal, the rule that looks every four hours, the past test and the charts all come through here."""
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from . import engine as E
from . import models as M
from .candles import BAR, DAY, KEEP, daily, update, update_fees
from .exchange import Api, Refused, Unknown
from .legacy import adopt
from .store import Store

CHUNK = 30                                                         # days judged from one set of matrices: it bounds the memory
FACTS = "facts"


class Library:
    def __init__(self, home: Path, api: Api, say: Callable[[str], None] = lambda text: None):
        self.store, self.api, self.say = Store(home / "data.db"), api, say
        self.work, self.near, self.lock = {"pieces": 0, "days": 0}, {}, threading.Lock()
        adopt(self.store, home)

    def count(self, **more: int) -> None:
        with self.lock:
            self.work = {k: v + more.get(k, 0) for k, v in self.work.items()}

    # ------------------------------------------------------------ prices
    def prices(self, a: int, b: int, only: set[str] | None = None, quiet: bool = False) -> int:
        """Make the candles whole from ``a`` to ``b``; returns how many trading coins lack the last one."""
        missing, n = update(self.store, self.api, a, b, (lambda i, of: None) if quiet else
                            lambda i, of: self.say(f"جلب الأسعار الناقصة {i} من {of}"), only)
        self.count(pieces=n)
        return missing

    def fees(self, a: int, b: int) -> None:
        def say(i: int, of: int) -> None:
            self.say(f"جلب رسوم التمويل الناقصة {i} من {of} يومًا" + "، وقد تتوقف دقائق: Binance تحدد سرعتها" * (of > 140))
        self.count(pieces=update_fees(self.store, self.api, a, b, say))

    def chart(self, coin: str, a: int, b: int) -> list[list[float]]:
        """Time, open, high, low, close: from the store, and only the end that it lacks from the exchange."""
        x, y = self.store.spans().get(coin, (b, b))
        kept = self.store.candles(a, min(b, y), [coin]).get(coin, np.empty((0, 6))) if x <= a else np.empty((0, 6))
        out, start = kept[:, :5].tolist(), max(a, y) if x <= a else a
        if start < b:
            try:
                k = self.api.get("/fapi/v1/klines", symbol=coin, interval="4h", startTime=start, endTime=b, limit=400)
                out += [[float(r[i]) for i in range(5)] for r in k]
            except (Refused, Unknown):
                if not out:
                    raise
        return out

    # ------------------------------------------------------------ the daily models
    def kinds(self) -> dict[str, str]:
        return {k: M.version(k) for k in (FACTS, *M.DAILY)}

    def lacking(self, days: Iterable[int]) -> dict[int, list[str]]:
        """Of each day that is not whole: what has to be computed."""
        days = list(days)
        have = {k: self.store.times(k, v, min(days), max(days)) for k, v in self.kinds().items()} if days else {}
        return {d: lack for d in days if (lack := [k for k, t in have.items() if d not in t])}

    def judge(self, days: Iterable[int], most: int = 25) -> None:
        """Every daily model on each of ``days`` (ms, 00:00 UTC) with the candles known by then; what is kept is not run again."""
        lack = self.lacking(days)
        if not lack:
            return
        todo = sorted(lack)
        missing = self.prices(todo[0] - KEEP * DAY, todo[-1])
        if missing > most:
            raise ValueError(f"{missing} عملة بلا آخر شمعة. حاول بعد دقائق")
        self.fees(todo[0] - 10 * DAY, todo[-1])
        kinds, done = self.kinds(), 0
        while todo:
            part = [d for d in todo if d < todo[0] + CHUNK * DAY]
            todo, a, b = todo[len(part):], part[0], part[-1]
            rows = self.store.candles(a - KEEP * DAY, b)
            m, when, coins = daily(rows, b, self.store.fees(a - 10 * DAY, b), KEEP + (b - a) // DAY)
            shared: dict = {}
            for d in part:
                self.say(f"تشغيل النماذج على يوم {done + 1} من {len(lack)}")
                day = E.Day(m, when, coins, int((d - b) // DAY) - 1, rows, shared)
                got = M.ask(day, lack[d])
                if FACTS in got:
                    got[FACTS] |= {"made": int(time.time() * 1000), "missing": missing if d == b else 0}
                self.store.keep(d, {(k, kinds[k]): v for k, v in got.items()})
                done += 1
                self.count(days=1)

    def day(self, t: int) -> dict | None:
        """A judged day: every coin with its place in each model's order and what the sizes need. Models that are missing are left out."""
        kinds = self.kinds()
        facts = self.store.answer(FACTS, kinds.pop(FACTS), t)
        if facts is None:
            return None
        said = {k: s for k, v in kinds.items() if (s := self.store.answer(k, v, t)) is not None}
        return {"day": str(np.datetime64(t, "ms").astype("datetime64[D]")), "made": facts["made"], "missing": facts["missing"],
                "entry": t + BAR, "due": t + BAR + E.HOLD * DAY, "models": list(said), "coins": M.rows(facts["coins"], said)}

    def latest(self) -> dict | None:
        """The last judged day. The page asks every few seconds: it is put together once."""
        key = (self.store.last(FACTS, M.version(FACTS)), self.work["days"], tuple(M.DAILY))
        if not key[0]:
            return None
        if self.near.get("key") != key:
            self.near = {"key": key, "day": self.day(key[0])}
        return self.near["day"]

    # ------------------------------------------------------------ models with their own timing
    def look(self, model: M.Timed, times: Iterable[int], most: int = 5, quiet: bool = False) -> None:
        """What ``model`` said at each of ``times`` (ends of candles); a kept moment is not looked at again."""
        v, times = M.version(model.name), list(times)
        have = self.store.times(model.name, v, min(times), max(times))
        todo = [t for t in times if t not in have]
        if not todo:
            return
        a, b = todo[0] - model.back * BAR, todo[-1]
        missing = self.prices(a, b, model.coins(), quiet)
        if missing > most:
            raise ValueError(f"{missing} عملة بلا آخر شمعة. إعادة المحاولة بعد دقيقة")
        rows = self.store.candles(a, b, model.coins())
        for n, t in enumerate(todo):
            if not quiet:
                self.say(f"تشغيل {model.label} على {n + 1} من {len(todo)} شمعة")
            coins, wide = model.look(rows, t)
            if not coins:
                raise ValueError(f"أسعار عملات {model.label} غير مكتملة")
            self.store.keep(t, {(model.name, v): {"made": int(time.time() * 1000), "missing": missing, "wide": wide, "coins": coins}})
        self.count(days=len(todo) * BAR // DAY)

    def looked(self, model: M.Timed, t: int = 0) -> dict | None:
        """What it said at ``t``, or the last time."""
        v = M.version(model.name)
        t = t or self.store.last(model.name, v)
        got = self.store.answer(model.name, v, t)
        return got and {"day": str(np.datetime64(t, "ms").astype("datetime64[m]")).replace("T", " "), "start": t, "entry": t,
                        "until": t + BAR, "due": t + model.span * BAR} | got
