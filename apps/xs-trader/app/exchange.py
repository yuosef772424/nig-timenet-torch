"""Binance USDT perpetuals over plain HTTPS: public candles and prices, and signed orders."""
import gzip
import hashlib
import hmac
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, Decimal

LIVE, TESTNET = "https://fapi.binance.com", "https://testnet.binancefuture.com"


class Refused(Exception):
    """The exchange answered no: nothing was done."""

    def __init__(self, code: int, msg: str):
        super().__init__(f"{msg} ({code})")
        self.code = code


class Unknown(Exception):
    """No clear answer: the request may or may not have been carried out."""


class Offline(Unknown):
    """No answer at all: the next request will most likely have none either."""


class Api:
    def __init__(self, base: str, key: str = "", secret: str = ""):
        self.base, self.key, self.secret = base, key, secret
        self.lock, self.used, self.minute, self.limit, self.shift = threading.Lock(), 0, 0, 1500, None

    def _room(self) -> None:
        """Wait for the next minute before the exchange's request limit is reached."""
        with self.lock:
            now = time.time()
            if int(now // 60) == self.minute and self.used > self.limit:
                time.sleep(61 - now % 60)
                self.used = 0

    def call(self, method: str, path: str, signed: bool = False, tries: int = 3, **p):
        for n in range(tries):
            self._room()
            q = {k: v for k, v in p.items() if v is not None}
            if signed:
                if self.shift is None:
                    self.shift = 0
                    self.shift = self.call("GET", "/fapi/v1/time")["serverTime"] - int(time.time() * 1000)
                q |= {"timestamp": int(time.time() * 1000) + self.shift, "recvWindow": 5000}
            text = urllib.parse.urlencode(q)
            if signed:
                text += "&signature=" + hmac.new(self.secret.encode(), text.encode(), hashlib.sha256).hexdigest()
            req = urllib.request.Request(f"{self.base}{path}?{text}", method=method,
                                         headers={"Accept-Encoding": "gzip"} | ({"X-MBX-APIKEY": self.key} if signed else {}))
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    self.minute, self.used = int(time.time() // 60), int(r.headers.get("X-MBX-USED-WEIGHT-1M") or 0)
                    b = r.read()
                    return json.loads(gzip.decompress(b) if b[:2] == b"\x1f\x8b" else b)
            except urllib.error.HTTPError as e:
                body = e.read()
                body = (gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body).decode(errors="replace")
                try:
                    d = json.loads(body)
                    code, msg = int(d["code"]), str(d["msg"])
                except (ValueError, KeyError, TypeError):
                    code, msg = -e.code, body[:120]
                if e.code == 451:
                    raise Refused(-451, "Binance لا تعمل من موقعك الحالي") from None
                if e.code in (418, 429):
                    wait = int(e.headers.get("Retry-After") or 60)
                    if wait > 120 or n == tries - 1:
                        raise Refused(code, f"تجاوز حد الطلبات، حاول بعد {wait} ثانية") from None
                    time.sleep(wait)
                    continue
                if code == -1021 and n < tries - 1:                # the phone's clock drifted
                    self.shift = None
                    continue
                if e.code >= 500 or code in (-1006, -1007):
                    if method == "GET" and n < tries - 1:
                        time.sleep(1 + n)
                        continue
                    raise Unknown(f"{msg} ({code})") from None
                raise Refused(code, msg) from None
            except (OSError, ValueError) as e:                     # no connection, a timeout, a cut answer
                if method == "GET" and n < tries - 1:
                    time.sleep(1 + n)
                    continue
                raise Offline(f"لا يوجد اتصال: {e}") from None
        raise Unknown("لا يوجد جواب")

    def get(self, path: str, **p):
        return self.call("GET", path, **p)

    def rules(self, every: bool = False) -> dict[str, dict]:
        """The perpetuals that trade now; ``every``: also those that have stopped but are still listed."""
        out = {}
        for s in self.get("/fapi/v1/exchangeInfo")["symbols"]:
            live = s["status"] == "TRADING"
            if s["contractType"] == "PERPETUAL" and s["quoteAsset"] == "USDT" and (live or every):
                f = {x["filterType"]: x for x in s["filters"]}
                out[s["symbol"]] = {"live": live, "tick": f["PRICE_FILTER"]["tickSize"], "step": f["LOT_SIZE"]["stepSize"],
                                    "min_qty": float(f["LOT_SIZE"]["minQty"]),
                                    "market_step": f["MARKET_LOT_SIZE"]["stepSize"],
                                    "max_qty": float(f["MARKET_LOT_SIZE"]["maxQty"]),
                                    "min_usdt": float(f.get("MIN_NOTIONAL", {}).get("notional", 5))}
        return out

    def quotes(self) -> dict[str, tuple[float, float]]:
        return {t["symbol"]: (float(t["bidPrice"]), float(t["askPrice"])) for t in self.get("/fapi/v1/ticker/bookTicker")}


def smallest(rule: dict, price: float, slip: float = 0.0) -> float:
    """The smallest quantity the exchange takes when the limit is ``slip`` below ``price``, rounded down to its tick."""
    limit = float(cut(price * (1 - slip), rule["tick"])) or price
    return float(cut(max(rule["min_qty"], rule["min_usdt"] * 1.005 / limit), rule["step"], up=True))


def cut(x: float, step: str, up: bool | None = None) -> str:
    """``x`` on the exchange's grid as plain text; ``up``: round up or down (None: towards zero)."""
    s, how = Decimal(step).normalize(), ROUND_DOWN if up is None else ROUND_CEILING if up else ROUND_FLOOR
    return format((Decimal(repr(float(x))) / s).to_integral_value(how) * s, "f")


class Exchange:
    """Real orders (testnet or live). Every order carries an id made by the desk, so that one whose answer was lost is
    looked up and never sent twice."""
    TAKER, MAKER = 0.0005, 0.0002

    def __init__(self, api: Api, slip: float):
        self.api, self.slip, self._most = api, slip, {}

    def most(self) -> dict[str, int]:
        """The highest leverage of each coin (that of its smallest positions)."""
        if not self._most:
            self._most = {c["symbol"]: max(int(b["initialLeverage"]) for b in c["brackets"])
                          for c in self.api.call("GET", "/fapi/v1/leverageBracket", signed=True)}
        return self._most

    def prepare(self, coin: str, high: bool) -> int:
        """Cross margin always: with isolated margin a high leverage closes a trade after a move of one or two percent.
        ``high``: also the highest leverage the account may use. Returns it (0: left as it is). Sends no order."""
        try:
            self.api.call("POST", "/fapi/v1/marginType", signed=True, symbol=coin, marginType="CROSSED")
        except Refused as e:
            if e.code != -4046:                                    # it is cross already
                raise Refused(e.code, f"تعذر ضبط الهامش المشترك Cross: {e}") from None
        if not high:
            return 0
        top = self.most().get(coin, 20)
        for n in [top, *(x for x in (50, 20, 10, 5) if x < top)]:   # a new account may use less than the coin allows
            try:
                return int(self.api.call("POST", "/fapi/v1/leverage", signed=True, symbol=coin, leverage=n)["leverage"])
            except Refused as e:
                last = e
        raise last

    def ready(self) -> None:
        if self.api.call("GET", "/fapi/v1/positionSide/dual", signed=True)["dualSidePosition"]:
            raise Refused(0, "حسابك على وضع Hedge. حوّله إلى One-way من إعدادات العقود في Binance")

    def account(self) -> dict:
        """``equity`` in USDT, and ``danger``: at 1 the exchange liquidates."""
        a = self.api.call("GET", "/fapi/v3/account", signed=True)
        own = float(a["totalMarginBalance"])
        return {"equity": own, "danger": float(a.get("totalMaintMargin") or 0) / own if own > 0 else 0.0}

    def positions(self) -> dict[str, float]:
        return {p["symbol"]: float(p["positionAmt"]) for p in self.api.call("GET", "/fapi/v3/positionRisk", signed=True)
                if float(p["positionAmt"])}

    def find(self, coin: str, cid: str) -> dict | None:
        try:
            return self.api.call("GET", "/fapi/v1/order", signed=True, symbol=coin, origClientOrderId=cid)
        except Refused as e:
            if e.code == -2013:
                return None
            raise

    def send(self, coin: str, cid: str, side: int, **p) -> dict:
        """The order as the exchange has it. Raises Refused if it was not taken, Unknown if that cannot be learned."""
        try:
            return self.api.call("POST", "/fapi/v1/order", signed=True, symbol=coin, newClientOrderId=cid,
                                 side="BUY" if side > 0 else "SELL", newOrderRespType="RESULT", **p)
        except Unknown:
            for wait in (1, 2, 4):
                time.sleep(wait)
                got = self.find(coin, cid)
                if got:
                    return got
            raise Refused(0, "لم يصل الأمر إلى Binance") from None

    def settled(self, coin: str, cid: str, o: dict) -> dict:
        """An order that ends at once may first be answered as NEW: ask until it has ended."""
        for wait in (0.3, 0.7, 1.5, 3):
            if o["status"] not in ("NEW", "PARTIALLY_FILLED"):
                return o
            time.sleep(wait)
            o = self.find(coin, cid) or o
        raise Unknown("الأمر ما زال معلقًا عند Binance")

    @staticmethod
    def filled(o: dict) -> tuple[float, float]:
        return float(o["executedQty"]), float(o.get("avgPrice") or 0)

    def enter(self, lot: dict, rule: dict, quote: tuple) -> tuple[float, float]:
        q = lot["side"]
        price = quote[1] * (1 + self.slip) if q > 0 else quote[0] * (1 - self.slip)
        o = self.send(lot["coin"], lot["id"] + "-e", q, type="LIMIT", timeInForce="IOC", quantity=cut(lot["want"], rule["step"]),
                      price=cut(price, rule["tick"], up=q > 0))
        return self.filled(self.settled(lot["coin"], lot["id"] + "-e", o))

    def target(self, lot: dict, rule: dict, left: float) -> dict:
        return self.send(lot["coin"], f"{lot['id']}-t{lot['tp_n']}", -lot["side"], type="LIMIT", timeInForce="GTC", reduceOnly="true",
                         quantity=cut(left, rule["step"]), price=cut(lot["target"], rule["tick"], up=lot["side"] > 0))

    def cancel(self, coin: str, cid: str) -> None:
        try:
            self.api.call("DELETE", "/fapi/v1/order", signed=True, symbol=coin, origClientOrderId=cid)
        except Refused as e:
            if e.code != -2011:                                    # it was filled or cancelled already
                raise

    def leave(self, lot: dict, rule: dict, left: float) -> tuple[float, float]:
        o = self.send(lot["coin"], f"{lot['id']}-x{lot['exit_n']}", -lot["side"], type="MARKET", reduceOnly="true",
                      quantity=cut(left, rule["step"]))
        return self.filled(self.settled(lot["coin"], f"{lot['id']}-x{lot['exit_n']}", o))
