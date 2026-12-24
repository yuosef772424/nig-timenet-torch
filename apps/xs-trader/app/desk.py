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

from . import engine as E
from . import older as O
from .candles import BAR, DAY, Candles, funding
from .exchange import LIVE, TESTNET, Api, Exchange, Refused, Unknown, cut
from .past import Past, moment
from .sizing import RULES, SPAN, TIMING, choose, size, table

HOME = Path(os.environ.get("XS_HOME", Path.home() / ".xs-trader"))
SETTINGS = {"capital": (5000.0, 10, 1e7), "fixed_usdt": (0.0, 0, 1e6), "max_trade_pct": (3.0, 0.1, 10), "max_gross": (1.0, 0.1, 1.5),
            "slip_pct": (0.3, 0.05, 2), "stop_fall_pct": (20.0, 1, 50), "auto_close": (True, 0, 1), "small": (True, 0, 1),
            "small_gross": (3.0, 1, 5), "strategy": ("both",)}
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
    """A signal of ``day`` made before the two older models came lacks their nominations."""
    return bool(signal and signal["day"] == day and "models" in signal)


def read(f: Path, other):
    return json.loads(f.read_text()) if f.exists() else other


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
        self.lock, self.job = threading.RLock(), {"busy": False, "text": "", "error": "", "kind": ""}
        self.data = Api(data_url or os.environ.get("XS_DATA_URL", LIVE))
        self.file = HOME / f"state-{self.mode}.json"
        self.state = {"settings": {}, "lots": [], "peak": 0.0} | read(self.file, {})
        self.settings = {k: self.state["settings"].get(k, v[0]) for k, v in SETTINGS.items()}
        if self.mode == "paper":
            self.api, self.broker = self.data, Paper(self.data)
        else:
            keys = read(HOME / f"keys-{self.mode}.json", None)
            if not keys:
                raise SystemExit(f"لا توجد مفاتيح. شغّل:  ./xs keys {self.mode}")
            self.api = Api(os.environ.get("XS_TRADE_URL", LIVE if self.mode == "live" else TESTNET), keys["key"], keys["secret"])
            self.broker = Exchange(self.api, self.settings["slip_pct"] / 100)
        self.past = Past(HOME, self.data, lambda text: self.job.update(text=text))
        self.timed, self.looking = {"busy": False, "error": "", "tried": 0}, threading.Lock()
        self.plans, self.notes, self._rules, self._rules_at, self.tried = {}, [], {}, 0, 0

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

    def set(self, new: dict) -> None:
        for k, v in new.items():
            if k not in SETTINGS:
                raise ValueError(f"إعداد غير معروف: {k}")
            if k == "strategy":
                if v not in RULES:
                    raise ValueError("طريقة غير معروفة")
                self.settings[k] = v
                continue
            start, low, high = SETTINGS[k]
            v = bool(v) if isinstance(start, bool) else float(v)
            if not isinstance(start, bool) and not (low <= v <= high):
                raise ValueError(f"القيمة خارج المسموح ({low} إلى {high:g})")
            self.settings[k] = v
        if self.mode != "paper":
            self.broker.slip = self.settings["slip_pct"] / 100
        self.plans.clear()
        self.save()

    def begin(self, kind: str, text: str) -> None:
        """One long job at a time: both fetch many candles."""
        with self.lock:
            if self.job["busy"]:
                raise ValueError("يوجد حساب آخر جارٍ. انتظر حتى ينتهي")
            self.job = {"busy": True, "text": text, "error": "", "kind": kind}

    # ------------------------------------------------------------ past days
    def look_back(self, first: str, last: str, strategy: str = "") -> None:
        """What the desk would have done from ``first`` to ``last`` with the present settings. Touches no trade of yours."""
        error = ""
        try:
            self.past.run(first, last, self.settings | ({"strategy": strategy} if strategy else {}), now())
        except Exception as e:
            error = str(e) or type(e).__name__
        self.job = {"busy": False, "text": "", "error": error, "kind": "past"}
        if not error:
            tell("الاختبار التاريخي جاهز", f"{first} إلى {last}")

    def chart(self, coin: str, start: int, end: int) -> list[list[float]]:
        """The four-hour candles of a trade and a few days around it: time, open, high, low, close."""
        if not re.fullmatch(r"[A-Z0-9]{2,20}USDT", coin) or not 0 < end - start < 60 * DAY:
            raise ValueError("?")
        k = self.data.get("/fapi/v1/klines", symbol=coin, interval="4h", startTime=start, endTime=end, limit=400)
        return [[float(r[i]) for i in range(5)] for r in k]

    # ------------------------------------------------------------ the signal
    def signal(self) -> dict | None:
        files = sorted(HOME.glob("signal-*.json"))
        return read(files[-1], None) if files else None

    def offered(self) -> dict | None:
        """The signal as the chosen strategy trades it, good until ``until``."""
        how = self.settings["strategy"]
        if how == TIMING:
            s = read(HOME / "panel.json", None)
            return s and s | {"strategy": how}
        s = self.signal()
        return s and s | {"coins": choose(s["coins"], how), "strategy": how, "until": s["entry"] - BAR + DAY}

    def scan(self) -> dict:
        """PANEL's own rule on the candles that have just closed. Apart from the daily job: its first minutes count."""
        with self.looking:
            t = now() // BAR * BAR
            have = read(HOME / "panel.json", None)
            if have and have["start"] == t:
                return have
            self.timed |= {"busy": True, "error": "", "tried": now()}
            try:
                box, net = Candles(HOME / "panel-candles.npz"), O.load()
                missing = box.update(self.data, t, only=set(net[1]), keep=24)
                if missing > 5:
                    raise ValueError(f"{missing} عملة بلا آخر شمعة. إعادة المحاولة بعد دقيقة")
                rows, wide = O.timing(box.rows, t, BAR, net)
                if not rows:
                    raise ValueError("أسعار عملات PANEL غير مكتملة")
                s = {"day": moment(t), "start": t, "entry": t, "made": now(),
                     "until": t + BAR, "due": t + SPAN * BAR, "missing": missing, "wide": wide, "coins": rows}
                write(HOME / "panel.json", s)
            except Exception as e:
                self.timed |= {"busy": False, "error": str(e) or type(e).__name__}
                raise
            self.timed |= {"busy": False}
        n = sum(r["weight"] > 0 for r in rows)
        if n:
            tell(f"PANEL يرشح {n} عملة للشراء", "ادخل الآن: تأخر ساعة أضاع نحو 40% من الربح في الاختبار. الإغلاق بعد 8 ساعات")
        return s

    def make_signal(self) -> dict:
        """Fetch what is missing and run the models for the last midnight (UTC)."""
        end = now() // DAY * DAY
        day = str(np.datetime64(end, "ms").astype("datetime64[D]"))
        have = self.signal()
        if ready(have, day):
            return have
        self.begin("signal", "جلب أسعار العملات")
        try:
            box = Candles(HOME / "candles.npz")
            missing = box.update(self.data, end, lambda a, b: self.job.update(text=f"جلب أسعار العملات {a} من {b}"))
            if missing > 25:
                raise ValueError(f"{missing} عملة بلا آخر شمعة. حاول بعد دقائق")
            self.job["text"] = "تشغيل النماذج الثلاثة"
            m, days, coins = box.daily(end, funding(self.data, end))
            p = E.predict(m, days, coins, E.load_model())
            rows = table(p, coins, O.standing(box.rows, end, BAR, O.load()), every=True)
            s = {"day": day, "models": 3, "made": now(), "entry": end + BAR, "due": end + BAR + E.HOLD * DAY, "missing": missing,
                 "coins": rows}
            write(HOME / f"signal-{day}.json", s)
            for old in sorted(HOME.glob("signal-*.json"))[:-30]:
                old.unlink()
            self.job = {"busy": False, "text": "", "error": "", "kind": "signal"}
            tell("توقعات اليوم جاهزة", f"{sum(r['weight'] != 0 for r in choose(rows, self.settings['strategy']))} صفقة مرشحة")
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
            lots = self.open_lots()
            if cap <= 0:
                raise ValueError("لا يوجد رصيد USDT في حساب العقود")
            fall = (self.state["peak"] - self.total(quotes)) / cap * 100
            if fall > set_["stop_fall_pct"]:
                raise ValueError(f"الدخول موقوف: الهبوط {fall:.1f}% تجاوز الحد {set_['stop_fall_pct']:g}%")
            held = [x | {"usdt": x["want"] * (x["entry"] or x.get("price", 0)), "used": self.left(x) * x["entry"]} for x in lots]
            got = size(offer, picks, s["day"], cap, held, quotes, rules, set_)
            rows, small, gross, used = got["rows"], got["small"], got["gross"], got["used"]
            good = [r for r in rows if not r["why"]]
            pid, buy, sell = secrets.token_hex(8), *(sum(r["usdt"] for r in good if r["side"] == q) for q in (1, -1))
            self.plans = {pid: {"until": now() + 120_000, "rows": good, "day": s["day"], "due": s["due"], "small": small}}
            return {"id": pid, "rows": rows, "buy": buy, "sell": sell, "capital": cap, "used": used, "mode": self.mode,
                    "small": small, "gross": gross, "strategy": set_["strategy"],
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
                       "want": r["qty"], "price": r["price"],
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
        """Bring every open trade up to date with the exchange; close the ones that are due."""
        for lot in self.open_lots():
            with self.lock:
                if lot["status"] not in ("open", "pending"):
                    continue
                try:
                    self.follow(lot)
                    if lot["status"] == "open" and self.settings["auto_close"] and now() >= lot["due"]:
                        self.close(lot["id"], "انتهت المدة")
                except (Refused, Unknown) as e:
                    lot["why"] = str(e)
                self.save()
        with self.lock:
            self.state["peak"] = max(self.state["peak"], self.total(self.api.quotes()))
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

    def total(self, quotes: dict) -> float:
        out = 0.0
        for x in self.state["lots"]:
            if x["status"] in ("open", "closed"):
                b, a = quotes.get(x["coin"], (0, 0))
                out += self.pnl(x, b if x["side"] > 0 else a)
        return out

    def view(self) -> dict:
        """Everything the page shows apart from the signal."""
        quotes, error, differ, account = {}, "", [], {"equity": None, "danger": None}
        try:
            quotes = self.api.quotes()
            if self.mode != "paper":
                account, have = self.broker.account(), self.broker.positions()
                mine = {}
                for x in self.open_lots():
                    mine[x["coin"]] = mine.get(x["coin"], 0) + x["side"] * self.left(x)
                differ = [c for c, q in mine.items() if abs(have.get(c, 0) - q) > 1e-9 + 0.001 * abs(q)]
        except (Refused, Unknown) as e:
            error = str(e)
        lots = []
        for x in self.state["lots"][-400:]:
            b, a = quotes.get(x["coin"], (0, 0))
            price = b if x["side"] > 0 else a
            lots.append(x | {"price": price, "pnl": self.pnl(x, price) if x["qty"] else 0.0, "left": self.left(x)})
        total = self.total(quotes) if quotes else None
        return {"mode": self.mode, "settings": self.settings, "limits": {k: v[1:] for k, v in SETTINGS.items()}, "lots": lots[::-1],
                "total": total, "peak": self.state["peak"], "job": self.job, "timed": self.timed, "error": error, "differ": differ,
                "notes": self.notes[-5:], "now": now(), "quotes": quotes, **account,
                "size": sum(self.left(x) * x["entry"] for x in self.open_lots())}

    def loop(self) -> None:
        """The background work, for as long as the program runs."""
        last = 0
        while True:
            try:
                s, t = self.signal(), now()
                day = str(np.datetime64(t, "ms").astype("datetime64[D]"))
                wanted = self.settings["strategy"] != TIMING and not ready(s, day) and t % DAY > 5 * 60_000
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
        """What cannot wait for ``loop``: PANEL's rule as soon as a candle has closed, and the closing of a trade that is due."""
        t = now()
        if self.settings["strategy"] == TIMING and t % BAR > 8000 and t - self.timed["tried"] > 60_000:
            have = read(HOME / "panel.json", None)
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
