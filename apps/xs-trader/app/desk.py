"""The desk: today's signal, the trades you picked, and what became of them. One state file for each mode.

Nothing is traded that was not picked in the browser. After that the desk alone closes a trade: at its target, or after five
days if ``auto_close`` is on."""
import json
import os
import secrets
import shutil
import subprocess
import threading
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np

from . import engine as E
from .candles import BAR, DAY, Candles, funding
from .exchange import LIVE, TESTNET, Api, Exchange, Refused, Unknown, cut, smallest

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
        self.lock, self.job = threading.RLock(), {"busy": False, "text": "", "error": ""}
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
            start, low, high = SETTINGS[k]
            v = bool(v) if isinstance(start, bool) else float(v)
            if not isinstance(start, bool) and not (low <= v <= high):
                raise ValueError(f"القيمة خارج المسموح ({low} إلى {high:g})")
            self.settings[k] = v
        if self.mode != "paper":
            self.broker.slip = self.settings["slip_pct"] / 100
        self.plans.clear()
        self.save()

    # ------------------------------------------------------------ the signal
    def signal(self) -> dict | None:
        files = sorted(HOME.glob("signal-*.json"))
        return read(files[-1], None) if files else None

    def make_signal(self) -> dict:
        """Fetch what is missing and run the models for the last midnight (UTC)."""
        end = now() // DAY * DAY
        day = str(np.datetime64(end, "ms").astype("datetime64[D]"))
        have = self.signal()
        if have and have["day"] == day:
            return have
        if self.job["busy"]:
            raise ValueError("الحساب جارٍ")
        self.job = {"busy": True, "text": "جلب أسعار العملات", "error": ""}
        try:
            box = Candles(HOME / "candles.npz")
            missing = box.update(self.data, end, lambda a, b: self.job.update(text=f"جلب أسعار العملات {a} من {b}"))
            if missing > 25:
                raise ValueError(f"{missing} عملة بلا آخر شمعة. حاول بعد دقائق")
            self.job["text"] = "تشغيل النموذج"
            m, days, coins = box.daily(end, funding(self.data, end))
            p = E.predict(m, days, coins, E.load_model())
            rows = [{"coin": coins[j], "score": round(float(p["score"][j]), 4), "risk": round(float(p["risk"][j]), 4),
                     "weight": float(p["weight"][j]), "plain": float(p["plain"][j]), "dropped": bool(p["dropped"][j]),
                     "atr": float(p["atr"][j]), "close": float(p["close"][j]), "turnover": float(p["turnover"][j])}
                    for j in np.argsort(-np.nan_to_num(p["score"], nan=-1)) if p["universe"][j]]
            s = {"day": day, "made": now(), "entry": end + BAR, "due": end + BAR + E.HOLD * DAY, "missing": missing, "coins": rows}
            write(HOME / f"signal-{day}.json", s)
            for old in sorted(HOME.glob("signal-*.json"))[:-30]:
                old.unlink()
            self.job = {"busy": False, "text": "", "error": ""}
            tell("توقعات اليوم جاهزة", f"{sum(r['weight'] != 0 for r in rows)} صفقة مقترحة")
            return s
        except Exception as e:
            self.job = {"busy": False, "text": "", "error": str(e)}
            raise

    # ------------------------------------------------------------ picking trades
    def plan(self, picks: list[str]) -> dict:
        """What the picked coins would become. Nothing is sent. The plan can be carried out for two minutes, once."""
        s = self.signal()
        if not s or s["day"] != str(np.datetime64(now(), "ms").astype("datetime64[D]")):
            raise ValueError("لا توجد توقعات لليوم. اضغط تحديث أولًا")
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
            top, rows, slip = cap * set_["max_trade_pct"] / 100, [], set_["slip_pct"] / 100
            can = [c for c in offer if c in rules and min(quotes.get(c, (0,)))]
            floor = {c: smallest(rules[c], quotes[c][0], slip) * quotes[c][0] for c in can}
            # a small capital: the model's own amounts are too small for the exchange in more than one trade of ten
            few = np.mean([cap / E.HOLD * abs(offer[c]["weight"]) < v for c, v in floor.items()] or [0]) > 0.1
            small = bool(set_["small"] and not set_["fixed_usdt"] and few)
            if small:
                top = max(top, 2 * min(floor.values()))            # not the few coins whose smallest order is large
            for side in (1, -1):
                leg = [c for c in picks if offer[c]["weight"] * side > 0]
                whole = sum(abs(r["weight"]) for r in offer.values() if r["weight"] * side > 0)
                mine = sum(abs(offer[c]["weight"]) for c in leg)
                for c in leg:
                    r, why, quote = offer[c], "", quotes.get(c)
                    usdt = min(top, set_["fixed_usdt"] or cap / E.HOLD * abs(r["weight"]) * whole / mine)
                    row = {"coin": c, "side": side, "usdt": 0.0, "price": 0.0, "target": 0.0, "qty": 0.0, "why": ""}
                    if c not in rules or not quote or not min(quote):
                        why = "غير متاحة للتداول الآن"
                    elif any(x["coin"] == c and x["day"] == s["day"] for x in lots):
                        why = "دخلتها اليوم"
                    elif any(x["coin"] == c and x["side"] != side for x in lots):
                        why = "لديك صفقة مفتوحة بالاتجاه المعاكس"
                    else:
                        price, least = quote[1] if side > 0 else quote[0], smallest(rules[c], quote[0], slip)
                        qty = least if small else float(cut(min(usdt / price, rules[c]["max_qty"]), rules[c]["step"]))
                        target = price + side * E.TARGET * r["atr"]
                        row |= {"usdt": qty * price, "price": price, "target": target, "qty": qty, "moved": (price / r["close"] - 1) * 100}
                        if small and qty * price > top:
                            why = f"أقل مبلغ لها ({qty * price:.0f} USDT) كبير على رأس مالك"
                        elif qty < least:
                            why = f"المبلغ {usdt:.1f} أقل من حد المنصة ({least * price:.1f} USDT)"
                        elif target <= 0:
                            why = "هدف الربح غير ممكن"
                    rows.append(row | {"why": why})
            good = [r for r in rows if not r["why"]]
            used = sum(self.left(x) * x["entry"] for x in lots if x["status"] == "open")
            gross = set_["small_gross"] if small else set_["max_gross"]
            room, order = cap * gross - used, sorted(good, key=lambda r: -abs(offer[r["coin"]]["weight"]))
            if small:                                              # a fifth of it each day: the strongest, in turn from both sides
                mine = [x for x in lots if x["day"] == s["day"]]
                room = min(room, cap * gross / E.HOLD - sum(x["want"] * (x["entry"] or x.get("price", 0)) for x in mine))
                strong = [sorted((r for r in good if r["side"] == q), key=lambda r, q=q: -q * offer[r["coin"]]["score"])
                          for q in (1, -1)]
                order = [r for pair in zip_longest(*strong) for r in pair if r]
            for r in order:
                if r["usdt"] > room:
                    r["why"] = "خارج ميزانية اليوم" if small else "تتجاوز الحد الأقصى للحجم الكلي"
                else:
                    room -= r["usdt"]
            good = [r for r in rows if not r["why"]]
            pid, buy, sell = secrets.token_hex(8), *(sum(r["usdt"] for r in good if r["side"] == q) for q in (1, -1))
            self.plans = {pid: {"until": now() + 120_000, "rows": good, "day": s["day"], "due": s["due"], "small": small}}
            return {"id": pid, "rows": rows, "buy": buy, "sell": sell, "capital": cap, "used": used, "mode": self.mode,
                    "small": small, "gross": gross,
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
                       "qty": 0.0, "entry": 0.0, "target": 0.0, "atr3": abs(r["target"] - r["price"]), "opened": now(), "due": plan["due"],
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
        lot |= {"status": "open", "qty": qty, "entry": price, "target": price + lot["side"] * lot["atr3"], "why": ""}
        self.save()

    def protect(self, lot: dict, rule: dict) -> None:
        """Put the profit target on the exchange, where it works with the phone switched off."""
        if self.mode == "paper" or lot["status"] != "open" or lot["tp_live"]:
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
                        self.close(lot["id"], "انتهت 5 أيام")
                except (Refused, Unknown) as e:
                    lot["why"] = str(e)
                self.save()
        with self.lock:
            self.state["peak"] = max(self.state["peak"], self.total(self.api.quotes()))
            self.save()

    def follow(self, lot: dict) -> None:
        if self.mode == "paper":
            hit = self.broker.reached(lot) if lot["status"] == "open" else None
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
                "total": total, "peak": self.state["peak"], "job": self.job, "error": error, "differ": differ,
                "notes": self.notes[-5:], "now": now(), "quotes": quotes, **account,
                "size": sum(self.left(x) * x["entry"] for x in self.open_lots())}

    def loop(self) -> None:
        """The background work, for as long as the program runs."""
        last = 0
        while True:
            try:
                s, t = self.signal(), now()
                if (not s or s["day"] != str(np.datetime64(t, "ms").astype("datetime64[D]"))) and t % DAY > 5 * 60_000 \
                        and t - self.tried > 10 * 60_000 and not self.job["busy"]:
                    self.tried = t
                    self.make_signal()
                if t - last > (300_000 if self.mode == "paper" else 60_000):
                    last = t
                    self.watch()
            except Exception as e:                                 # the page shows it; the loop must live on
                self.note(f"خطأ: {e}")
            time.sleep(15)


def tell(title: str, text: str) -> None:
    if shutil.which("termux-notification"):
        subprocess.run(["termux-notification", "--title", title, "--content", text], check=False, timeout=20)
