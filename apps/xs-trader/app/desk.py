"""The desk: today's signal, the trades you picked, and what became of them. One state file for each mode.

Nothing is traded that was not picked in the browser. After that the desk alone closes a trade: at its target, or after five
days if ``auto_close`` is on."""
import json
import os
import re
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import models as M
from .candles import BAR, DAY
from .exchange import LIVE, TESTNET, Api, Exchange, Offline, Refused, Unknown, cut
from .library import Library
from .past import Past
from .sizing import CHOICE, OLD, choose, lean, size, valid

HOME = Path(os.environ.get("XS_HOME", Path.home() / ".xs-trader"))
SETTINGS = {"capital": (5000.0, 10, 1e7), "fixed_usdt": (0.0, 0, 1e6), "max_trade_pct": (3.0, 0.1, 10), "max_gross": (1.0, 0.1, 1.5),
            "slip_pct": (0.3, 0.05, 2), "stop_fall_pct": (20.0, 1, 50), "auto_close": (True, 0, 1), "small": (True, 0, 1),
            "small_gross": (3.0, 1, 5)}
MODES = ("paper", "testnet", "live")


def now() -> int:
    return int(time.time() * 1000)


def write(f: Path, d, private: bool = False) -> None:
    """All or nothing: a phone that dies in the middle leaves the old file."""
    tmp = f.with_suffix(".tmp")
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644), "w") as h:
        json.dump(d, h, ensure_ascii=False)
        h.flush()
        os.fsync(h.fileno())
    tmp.replace(f)


def ready(signal: dict | None, day: str) -> bool:
    """A signal of ``day`` made before a model came lacks its order."""
    return bool(signal and signal["day"] == day and set(signal["models"]) == set(M.DAILY))


def read(f: Path, other):
    return json.loads(f.read_text()) if f.exists() else other


def amount(k: str, v) -> float | bool:
    start, low, high = SETTINGS[k]
    v = bool(v) if isinstance(start, bool) else float(v)
    if not isinstance(start, bool) and not low <= v <= high:
        raise ValueError(f"القيمة خارج المسموح ({low} إلى {high:g})")
    return v


def config() -> dict:
    return {"mode": "paper"} | read(HOME / "config.json", {})


class Paper:
    """No orders: fills at the present ask or bid, the target when a later candle reached it."""
    TAKER, MAKER = 0.0005, 0.0002

    def __init__(self, data: Api):
        self.api = data

    def enter(self, lot, rule, quote):
        return float(cut(lot["want"], rule["step"])), quote[1] if lot["side"] > 0 else quote[0]

    def leave(self, lot, rule, left):
        b, a = self.api.quotes()[lot["coin"]]
        return left, b if lot["side"] > 0 else a

    def reached(self, lot) -> int | None:
        """The time of the first five-minute candle after ``seen`` that touched the target."""
        for k in self.api.get("/fapi/v1/klines", symbol=lot["coin"], interval="5m", startTime=lot["seen"], limit=1000):
            if int(k[6]) >= now():
                break
            if float(k[2]) >= lot["target"] if lot["side"] > 0 else float(k[3]) <= lot["target"]:
                return int(k[6])
            lot["seen"] = int(k[6]) + 1
        return None


class Desk:
    def __init__(self, data_url: str = ""):
        HOME.mkdir(parents=True, exist_ok=True)
        self.mode = config()["mode"]
        if self.mode not in MODES:
            raise SystemExit(f"unknown mode {self.mode}")
        self.lock, self.start, self.failed = threading.RLock(), threading.Lock(), (0, "")
        self.job = {"busy": False, "text": "", "error": "", "kind": ""}
        self.data = Api(data_url or os.environ.get("XS_DATA_URL", LIVE))
        self.file = HOME / f"state-{self.mode}.json"
        self.state = {"settings": {}, "lots": []} | read(self.file, {})
        kept = self.state["settings"]
        self.settings = {k: kept.get(k, v[0]) for k, v in SETTINGS.items()}
        old = dict(zip(CHOICE, OLD[kept["strategy"]], strict=True)) if kept.get("strategy") in OLD else CHOICE
        self.settings |= {k: kept.get(k, v) for k, v in old.items()}
        for x in self.state["lots"]:                               # trades of a version that did not write down whose they were
            x.setdefault("choice", {k: self.settings[k] for k in CHOICE})
        self.state.setdefault("peaks", {self.book(self.settings): self.state.pop("peak", 0.0)})
        if self.mode == "paper":
            self.api, self.broker = self.data, Paper(self.data)
        else:
            keys = read(HOME / f"keys-{self.mode}.json", None)
            if not keys:
                raise SystemExit(f"لا توجد مفاتيح. شغّل:  ./xs keys {self.mode}")
            self.api = Api(os.environ.get("XS_TRADE_URL", LIVE if self.mode == "live" else TESTNET), keys["key"], keys["secret"])
            self.broker = Exchange(self.api, self.settings["slip_pct"] / 100)
        self.lib = Library(HOME, self.data, lambda text: self.job.update(text=text))
        self.past = Past(self.lib, lambda text: self.job.update(text=text))
        self.timed, self.looking = {"busy": False, "error": "", "tried": 0}, threading.Lock()
        self.plans, self.notes, self._rules, self._rules_at, self.tried = {}, [], {}, 0, 0
        self.priced, self.counted = (0, {}), {}

    # ------------------------------------------------------------ small things
    def save(self) -> None:
        self.state["settings"] = self.settings
        write(self.file, self.state)

    def rules(self) -> dict:
        if now() - self._rules_at > 6 * 3600_000:
            self._rules, self._rules_at = self.api.rules(), now()
        return self._rules

    def note(self, text: str) -> None:
        self.notes = [*self.notes, {"t": now(), "text": text}][-50:]

    def open_lots(self) -> list[dict]:
        return [x for x in self.state["lots"] if x["status"] in ("open", "pending")]

    @staticmethod
    def left(lot: dict) -> float:
        return max(0.0, round(lot["qty"] - sum(f[0] for f in lot["fills"].values()), 10))

    def pnl(self, lot: dict, price: float | None = None) -> float:
        """USDT after fees, before funding; what is still open is valued at ``price``."""
        parts = [(q, p, fee) for q, p, fee in lot["fills"].values()]
        if price and self.left(lot):
            parts.append((self.left(lot), price, self.broker.TAKER))
        return sum(lot["side"] * q * (p - lot["entry"]) - fee * q * p - self.broker.TAKER * q * lot["entry"] for q, p, fee in parts)

    def capital(self) -> float:
        own = self.settings["capital"]
        return own if self.mode == "paper" else min(own, self.broker.account()["equity"])

    def book(self, choice: dict) -> str:
        """On paper every model and side has a book of its own with the whole capital, so that they can be compared; elsewhere there is
        one account."""
        return f"{choice['model']} {choice['side']}" if self.mode == "paper" else ""

    def set(self, new: dict) -> None:
        if set(new) & set(CHOICE):
            self.settings |= valid(self.settings | new)
        for k, v in new.items():
            if k in CHOICE:
                continue
            if k not in SETTINGS:
                raise ValueError(f"إعداد غير معروف: {k}")
            self.settings[k] = amount(k, v)
        if self.mode != "paper":
            self.broker.slip = self.settings["slip_pct"] / 100
        self.plans.clear()
        self.save()

    def begin(self, kind: str, text: str) -> None:
        """One long job at a time: both fetch many candles."""
        with self.start:                                           # not ``lock``: that one waits for the exchange
            if self.job["busy"]:
                raise ValueError("يوجد حساب آخر جارٍ. انتظر حتى ينتهي")
            self.job = {"busy": True, "text": text, "error": "", "kind": kind}

    # ------------------------------------------------------------ past days
    def look_back(self, first: str, last: str, choice: dict | None = None) -> None:
        """What the desk would have done from ``first`` to ``last`` with the present settings. Touches no trade of yours."""
        error = ""
        try:
            self.past.run(first, last, self.settings | (choice or {}), now())
        except Exception as e:
            error = str(e) or type(e).__name__
        self.job = {"busy": False, "text": "", "error": error, "kind": "past"}
        if not error:
            tell("الاختبار التاريخي جاهز", f"{first} إلى {last}")

    def chart(self, coin: str, start: int, end: int) -> list[list[float]]:
        """The four-hour candles of a trade and a few days around it: time, open, high, low, close."""
        if not re.fullmatch(r"[A-Z0-9]{2,20}USDT", coin) or not 0 < end - start < 60 * DAY:
            raise ValueError("?")
        return self.lib.chart(coin, start, end)

    # ------------------------------------------------------------ the signal
    def signal(self) -> dict | None:
        return self.lib.latest()

    def offered(self) -> dict | None:
        """The signal as the present choice trades it, good until ``until``."""
        how = {k: self.settings[k] for k in CHOICE}
        if how["model"] in M.TIMED:
            s = self.lib.looked(M.TIMED[how["model"]])
            return s and s | how
        s = self.signal()
        if s and how["model"] in M.LEANS and how["side"] == "both":
            how["up"] = round(lean(s["coins"], how["model"]), 4)    # where it sees the market today
        return s and s | how | {"coins": choose(s["coins"], *(how[k] for k in CHOICE)), "until": s["entry"] - BAR + DAY}

    def scan(self) -> dict:
        """The rule of a model with its own timing on the candles just closed. Apart from the daily job: the first minutes count."""
        model = M.TIMED[self.settings["model"]]
        with self.looking:
            t = now() // BAR * BAR
            have = self.lib.looked(model)
            if have and have["start"] == t:
                return have
            self.timed |= {"busy": True, "error": "", "tried": now()}
            try:
                self.lib.look(model, [t], quiet=True)
            except Exception as e:
                self.timed |= {"busy": False, "error": str(e) or type(e).__name__}
                raise
            self.timed |= {"busy": False}
            s = self.lib.looked(model, t)
        n = sum(r["weight"] > 0 for r in s["coins"])
        if n:
            tell(f"{model.label}: {n} عملة للشراء", "ادخل الآن: تأخر ساعة أضاع نحو 40% من الربح في الاختبار. الإغلاق بعد 8 ساعات")
        return s

    def make_signal(self) -> dict:
        """Fetch what is missing and run the models for the last midnight (UTC)."""
        end = now() // DAY * DAY
        day = str(np.datetime64(end, "ms").astype("datetime64[D]"))
        have = self.signal()
        if ready(have, day):
            return have
        self.begin("signal", "تحضير توقعات اليوم")
        try:
            self.lib.judge([end])
            s = self.signal()
            self.job = {"busy": False, "text": "", "error": "", "kind": "signal"}
            if self.settings["model"] not in M.TIMED:
                n = sum(r["weight"] != 0 for r in choose(s["coins"], *(self.settings[k] for k in CHOICE)))
                tell("توقعات اليوم جاهزة", f"{n} صفقة مرشحة")
            return s
        except Exception as e:
            self.job = {"busy": False, "text": "", "error": str(e), "kind": "signal"}
            raise

    # ------------------------------------------------------------ picking trades
    def plan(self, picks: list[str]) -> dict:
        """What the picked coins would become. Nothing is sent. The plan can be carried out for two minutes, once."""
        s = self.offered()
        if not s or s["until"] <= now():
            raise ValueError("لا توجد توقعات صالحة الآن. حدّث التوقعات أولًا")
        offer = {r["coin"]: r for r in s["coins"] if r["weight"]}
        picks = [c for c in dict.fromkeys(picks) if c in offer]
        if not picks:
            raise ValueError("لم تختر أي صفقة")
        with self.lock:
            cap, quotes, rules, set_ = self.capital(), self.api.quotes(), self.rules(), self.settings
            book = self.book(set_)
            lots = [x for x in self.open_lots() if self.book(x["choice"]) == book]
            if cap <= 0:
                raise ValueError("لا يوجد رصيد USDT في حساب العقود")
            fall = (self.state["peaks"].get(book, 0.0) - self.total(quotes, book)) / cap * 100
            if fall > set_["stop_fall_pct"]:
                raise ValueError(f"الدخول موقوف: الهبوط {fall:.1f}% تجاوز الحد {set_['stop_fall_pct']:g}%")
            held = [x | {"usdt": x["want"] * (x["entry"] or x.get("price", 0)), "used": self.left(x) * x["entry"]} for x in lots]
            got = size(offer, picks, s["day"], cap, held, quotes, rules, set_)
            rows, small, gross, used = got["rows"], got["small"], got["gross"], got["used"]
            good = [r for r in rows if not r["why"]]
            pid, buy, sell = secrets.token_hex(8), *(sum(r["usdt"] for r in good if r["side"] == q) for q in (1, -1))
            self.plans = {pid: {"until": now() + 120_000, "rows": good, "day": s["day"], "due": s["due"], "small": small,
                                "choice": {k: set_[k] for k in CHOICE}}}
            return {"id": pid, "rows": rows, "buy": buy, "sell": sell, "capital": cap, "used": used, "mode": self.mode,
                    "small": small, "gross": gross, **{k: set_[k] for k in CHOICE},
                    "late_hours": (now() - s["entry"]) / 3600_000, "due": s["due"], "fees": (buy + sell) * self.broker.TAKER * 2}

    def execute(self, pid: str, word: str = "") -> list[dict]:
        if self.mode == "live" and word != "LIVE":
            raise ValueError("اكتب LIVE للتأكيد")
        with self.lock:
            plan = self.plans.pop(pid, None)
            if not plan or plan["until"] < now():
                raise ValueError("انتهت صلاحية المراجعة. راجع الصفقات مرة أخرى")
            if self.mode != "paper":
                self.broker.ready()
            out, quotes, rules = [], self.api.quotes(), self.rules()
            for r in plan["rows"]:
                lot = {"id": "xs" + secrets.token_hex(6), "coin": r["coin"], "side": r["side"], "day": plan["day"],
                       "choice": plan["choice"], "want": r["qty"], "price": r["price"],
                       "qty": 0.0, "entry": 0.0, "target": 0.0, "atr3": abs(r["target"] - r["price"]) if r["target"] else 0.0,
                       "opened": now(), "due": plan["due"],
                       "seen": now(), "status": "pending", "fills": {}, "tp_n": 0, "tp_live": False, "exit_n": 0, "why": ""}
                self.state["lots"].append(lot)
                self.save()                                        # written before it is sent: a lost answer is looked up later
                try:
                    if self.mode != "paper":
                        lot["leverage"] = self.broker.prepare(lot["coin"], plan["small"])
                except (Refused, Unknown) as e:                    # no order was sent yet
                    lot |= {"status": "failed", "why": str(e)}
                    self.save()
                else:
                    self.enter(lot, rules[r["coin"]], quotes[r["coin"]])
                out.append({"coin": lot["coin"], "ok": lot["status"] == "open", "why": lot["why"]})
            return out

    def enter(self, lot: dict, rule: dict, quote: tuple) -> None:
        try:
            self.entered(lot, *self.broker.enter(lot, rule, quote))
            self.protect(lot, rule)
        except Refused as e:
            if lot["status"] == "pending":
                lot |= {"status": "failed", "why": str(e)}
            else:
                lot["why"] = f"لم يوضع هدف الربح: {e}"
        except Unknown as e:                                       # stays as it is; ``watch`` finds out
            lot["why"] = str(e)
        self.save()

    def entered(self, lot: dict, qty: float, price: float) -> None:
        if not qty:
            lot |= {"status": "failed", "why": "لم يُنفَّذ: السعر تحرك أكثر من الانزلاق المسموح"}
            return
        lot |= {"status": "open", "qty": qty, "entry": price, "why": "",
                "target": price + lot["side"] * lot["atr3"] if lot["atr3"] else 0.0}
        self.save()

    def protect(self, lot: dict, rule: dict) -> None:
        """Put the profit target on the exchange, where it works with the phone switched off."""
        if self.mode == "paper" or lot["status"] != "open" or lot["tp_live"] or not lot["target"]:
            return
        cid = f"{lot['id']}-t{lot['tp_n']}"
        if self.broker.find(lot["coin"], cid) is None:
            self.broker.target(lot, rule, self.left(lot))
        lot |= {"tp_live": True, "why": ""}

    # ------------------------------------------------------------ following and closing
    def finish(self, lot: dict, why: str) -> None:
        if self.left(lot) <= 0:
            lot |= {"status": "closed", "closed": now(), "reason": why, "tp_live": False, "why": ""}
            self.note(f"أُغلقت {lot['coin']}: {self.pnl(lot):+.2f} USDT")

    def watch(self) -> None:
        """Bring every open trade up to date with the exchange; close the ones that are due. Two in a row without an answer: the line is
        gone, and the others wait for the next round instead of holding everything up."""
        silent = 0
        for lot in self.open_lots():
            if silent == 2:
                break
            with self.lock:
                if lot["status"] not in ("open", "pending"):
                    continue
                try:
                    self.follow(lot)
                    if lot["status"] == "open" and self.settings["auto_close"] and now() >= lot["due"]:
                        self.close(lot["id"], "انتهت المدة")
                    silent = 0
                except (Refused, Unknown) as e:
                    lot["why"], silent = str(e), silent + 1 if isinstance(e, Offline) else 0
                self.save()
        with self.lock:
            quotes, peaks = self.api.quotes(), self.state["peaks"]
            for b in {self.book(x["choice"]) for x in self.state["lots"]}:
                peaks[b] = max(peaks.get(b, 0.0), self.total(quotes, b))
            self.save()

    def follow(self, lot: dict) -> None:
        if self.mode == "paper":
            hit = self.broker.reached(lot) if lot["status"] == "open" and lot["target"] else None
            if hit:
                lot["fills"]["t"] = [self.left(lot), lot["target"], self.broker.MAKER]
                self.finish(lot, "وصلت الهدف")
                lot["closed"] = hit
            elif lot["status"] == "pending":
                lot |= {"status": "failed", "why": "توقف البرنامج أثناء الدخول"}
            return
        if lot["status"] == "pending":
            o = self.broker.find(lot["coin"], lot["id"] + "-e")
            if o is None:
                lot |= {"status": "failed", "why": "لم يصل الأمر إلى Binance"}
            elif o["status"] not in ("NEW", "PARTIALLY_FILLED"):
                self.entered(lot, *self.broker.filled(o))
        if lot["status"] != "open":
            return
        if lot["exit_n"] and f"x{lot['exit_n']}" not in lot["fills"]:   # a closing order whose answer was lost
            self.took_exit(lot, self.broker.find(lot["coin"], f"{lot['id']}-x{lot['exit_n']}"))
        if lot["status"] == "open" and lot["tp_live"]:
            o = self.broker.find(lot["coin"], f"{lot['id']}-t{lot['tp_n']}")
            self.took_target(lot, o)
        if lot["status"] == "open" and not lot["tp_live"]:
            self.protect(lot, self.rules()[lot["coin"]])

    def took_target(self, lot: dict, o: dict | None) -> None:
        if o and float(o["executedQty"]):
            lot["fills"][f"t{lot['tp_n']}"] = [*self.broker.filled(o), self.broker.MAKER]
            self.finish(lot, "وصلت الهدف")
        if lot["status"] == "open" and (o is None or o["status"] not in ("NEW", "PARTIALLY_FILLED")):
            lot |= {"tp_live": False, "tp_n": lot["tp_n"] + 1}     # it was cancelled: a new one, with a new id

    def took_exit(self, lot: dict, o: dict | None) -> None:
        if o and float(o["executedQty"]):
            lot["fills"][f"x{lot['exit_n']}"] = [*self.broker.filled(o), self.broker.TAKER]
            self.finish(lot, lot.get("reason") or "إغلاق يدوي")

    def close(self, lid: str, why: str = "إغلاق يدوي") -> None:
        with self.lock:
            lot = next((x for x in self.open_lots() if x["id"] == lid and x["status"] == "open"), None)
            if lot is None:
                raise ValueError("الصفقة ليست مفتوحة")
            rule = self.rules().get(lot["coin"])
            if self.mode == "paper":
                lot["fills"]["x"] = [*self.broker.leave(lot, rule, self.left(lot)), self.broker.TAKER]
                self.finish(lot, why)
                return self.save()
            self.follow(lot)
            if lot["status"] != "open":
                return self.save()
            if lot["tp_live"]:                                     # the target first, so that both cannot fill
                cid = f"{lot['id']}-t{lot['tp_n']}"
                self.broker.cancel(lot["coin"], cid)
                self.took_target(lot, self.broker.find(lot["coin"], cid))
            if lot["status"] == "open":
                lot |= {"exit_n": lot["exit_n"] + 1, "reason": why}
                self.save()
                try:
                    q, p = self.broker.leave(lot, rule, self.left(lot))
                    lot["fills"][f"x{lot['exit_n']}"] = [q, p, self.broker.TAKER]
                except Refused as e:
                    if e.code != -2022:
                        raise
                    b, a = self.api.quotes()[lot["coin"]]          # there is no such position any more
                    lot["fills"][f"x{lot['exit_n']}"] = [self.left(lot), b if lot["side"] > 0 else a, self.broker.TAKER]
                    why = "أُغلقت خارج الأداة (السعر تقديري)"
                self.finish(lot, why)
            self.save()

    def total(self, quotes: dict, book: str | None = None) -> float:
        """The result so far in USDT, of one book or of all."""
        out = 0.0
        for x in self.state["lots"]:
            if x["status"] in ("open", "closed") and book in (None, self.book(x["choice"])):
                b, a = quotes.get(x["coin"], (0, 0))
                out += self.pnl(x, b if x["side"] > 0 else a)
        return out

    def view(self, old: int = 0) -> dict:
        """Everything the page shows apart from the signal. ``old``: prices of so many seconds ago will do."""
        quotes, error, differ, account = {}, "", [], {"equity": None, "danger": None}
        try:
            if now() - self.failed[0] < old * 1000:                # the line was just gone: the page does not wait for it again
                raise Unknown(self.failed[1])
            if now() - self.priced[0] > old * 1000:
                self.priced = now(), self.api.quotes()
            quotes = self.priced[1]
            if self.mode != "paper":
                account, have = self.broker.account(), self.broker.positions()
                mine = {}
                for x in self.open_lots():
                    mine[x["coin"]] = mine.get(x["coin"], 0) + x["side"] * self.left(x)
                differ = [c for c, q in mine.items() if abs(have.get(c, 0) - q) > 1e-9 + 0.001 * abs(q)]
        except (Refused, Unknown) as e:
            error = str(e)
            if isinstance(e, Offline):
                self.failed = now(), error
        lots = []
        for x in self.state["lots"][-400:]:
            b, a = quotes.get(x["coin"], (0, 0))
            price = b if x["side"] > 0 else a
            lots.append(x | {"price": price, "pnl": self.pnl(x, price) if x["qty"] else 0.0, "left": self.left(x)})
        total = self.total(quotes) if quotes else None
        return {"mode": self.mode, "settings": self.settings, "limits": {k: v[1:] for k, v in SETTINGS.items()}, "lots": lots[::-1],
                "total": total, "models": M.public(), "job": self.job, "timed": self.timed, "error": error, "differ": differ,
                "notes": self.notes[-5:], "now": now(), "quotes": quotes, **account, "kept": self.kept(),
                "size": sum(self.left(x) * x["entry"] for x in self.open_lots())}

    def kept(self) -> dict:
        """What the phone has of prices, judged days and tests; counted once in five minutes or after a job."""
        key = now() // 300_000, self.job["busy"], self.lib.work["days"]
        if self.counted.get("key") != key:
            self.counted = {"key": key} | self.lib.store.about() | {"broken": self.lib.store.broken}
        return {k: v for k, v in self.counted.items() if k != "key"}

    def loop(self) -> None:
        """The background work, for as long as the program runs."""
        last = 0
        while True:
            try:
                s, t = self.signal(), now()
                day = str(np.datetime64(t, "ms").astype("datetime64[D]"))
                wanted = self.settings["model"] not in M.TIMED and not ready(s, day) and t % DAY > 5 * 60_000
                if wanted and t - self.tried > 10 * 60_000 and not self.job["busy"]:
                    self.tried = t
                    self.make_signal()
                if t - last > (300_000 if self.mode == "paper" else 60_000):
                    last = t
                    self.watch()
            except Exception as e:                                 # the page shows it; the loop must live on
                self.note(f"خطأ: {e}")
            time.sleep(15)

    def tick(self) -> None:
        """What cannot wait for ``loop``: a rule with its own timing as soon as a candle has closed, and the closing of a due trade."""
        t, model = now(), M.TIMED.get(self.settings["model"])
        if model and t % BAR > 8000 and t - self.timed["tried"] > 60_000:
            have = self.lib.looked(model)
            if not have or have["start"] != t // BAR * BAR:
                self.scan()
        if self.settings["auto_close"] and any(x["status"] == "open" and t >= x["due"] for x in self.open_lots()):
            self.watch()

    def quick(self) -> None:
        while True:
            try:
                self.tick()
            except Exception as e:                                 # shown on the page; it is tried again in a minute
                self.note(f"خطأ: {e}")
                time.sleep(20)
            time.sleep(5)


def tell(title: str, text: str) -> None:
    if shutil.which("termux-notification"):
        subprocess.run(["termux-notification", "--title", title, "--content", text], check=False, timeout=20)
