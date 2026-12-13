"""PURPOSE: A small Binance USD-M futures REST client for the bot: symbol filters, book prices, account and positions,
    leverage / margin type, post-only and market orders, signed with HMAC-SHA256.
TAGS: binance, usd-m futures, fapi, rest client, hmac signature, post only, gtx, reduce only, testnet, filters
PITFALLS: the key and secret come from the environment (BINANCE_API_KEY / BINANCE_API_SECRET) and are never printed,
    logged or written; an error body is shortened before it is raised and never contains the key; ``testnet`` uses
    testnet.binancefuture.com (its prices are not the real market's); the futures API refuses some countries
    (HTTP 451); every quantity / price must be rounded with ``round_step`` to the symbol's step / tick before it is
    sent; reduce-only orders are exempt from the minimum notional, opening ones are not; one-way position mode is
    assumed (``check_one_way``).
"""

import hashlib
import hmac
import os
import time
from dataclasses import dataclass
from decimal import ROUND_DOWN, ROUND_UP, Decimal
from urllib.parse import urlencode

__all__ = ["LIVE_URL", "TESTNET_URL", "BinanceError", "SymbolRules", "round_step", "sign", "Binance"]

LIVE_URL = "https://fapi.binance.com"
TESTNET_URL = "https://testnet.binancefuture.com"


class BinanceError(RuntimeError):
    """An error answer of the API: ``code`` is Binance's error code (e.g. -5022 a post-only order that would trade)."""

    def __init__(self, status: int, code: int, msg: str):
        super().__init__(f"HTTP {status} code {code}: {msg[:300]}")
        self.status, self.code, self.msg = status, code, msg


@dataclass(frozen=True)
class SymbolRules:
    """The filters of one symbol that an order must respect."""
    symbol: str
    tick: float           # PRICE_FILTER tickSize
    step: float           # LOT_SIZE stepSize
    min_qty: float        # LOT_SIZE minQty
    min_notional: float   # MIN_NOTIONAL notional
    trading: bool         # status == TRADING


def round_step(x: float, step: float, up: bool = False) -> float:
    """``x`` rounded DOWN (``up``: UP) to a multiple of ``step``, in decimal arithmetic so 0.1 steps give clean
    numbers."""
    if step <= 0:
        return float(x)
    mode = ROUND_UP if up else ROUND_DOWN
    q = (Decimal(str(abs(x))) / Decimal(str(step))).to_integral_value(rounding=mode) * Decimal(str(step))
    return float(q) * (1 if x >= 0 else -1)


def sign(query: str, secret: str) -> str:
    """The HMAC-SHA256 hex signature Binance expects for ``query`` (the url-encoded parameters)."""
    return hmac.new(secret.encode(), query.encode(), hashlib.sha256).hexdigest()


class Binance:
    """The calls the bot makes. ``session``: an object with ``request(method, url, headers=, timeout=)`` returning a
    response with ``status_code`` and ``json()`` (requests.Session by default; tests pass a fake)."""

    def __init__(self, base_url: str = LIVE_URL, key: str | None = None, secret: str | None = None, session=None,
                 recv_window: int = 5000, timeout: float = 15.0):
        self.base = base_url.rstrip("/")
        self._key = key if key is not None else os.environ.get("BINANCE_API_KEY", "")
        self._secret = secret if secret is not None else os.environ.get("BINANCE_API_SECRET", "")
        if session is None:
            import requests
            session = requests.Session()
        self.session, self.recv_window, self.timeout = session, recv_window, timeout

    @property
    def has_keys(self) -> bool:
        return bool(self._key and self._secret)

    def _call(self, method: str, path: str, params: dict | None = None, signed: bool = False):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        headers = {}
        if signed:
            if not self.has_keys:
                raise RuntimeError("BINANCE_API_KEY / BINANCE_API_SECRET are not set: a signed call cannot be made")
            params.update(recvWindow=self.recv_window, timestamp=int(time.time() * 1000))
            query = urlencode(params)
            query += "&signature=" + sign(query, self._secret)
            headers["X-MBX-APIKEY"] = self._key
        else:
            query = urlencode(params)
        url = f"{self.base}{path}" + (f"?{query}" if query else "")
        r = self.session.request(method, url, headers=headers, timeout=self.timeout)
        try:
            body = r.json()
        except ValueError:
            body = {}
        if r.status_code >= 400 or (isinstance(body, dict) and int(body.get("code", 0) or 0) < 0):
            code = int(body.get("code", 0) or 0) if isinstance(body, dict) else 0
            msg = str(body.get("msg", "")) if isinstance(body, dict) else ""
            raise BinanceError(r.status_code, code, msg)
        return body

    # ---- public
    def rules(self) -> dict[str, SymbolRules]:
        out = {}
        for s in self._call("GET", "/fapi/v1/exchangeInfo")["symbols"]:
            f = {x["filterType"]: x for x in s.get("filters", [])}
            out[s["symbol"]] = SymbolRules(
                s["symbol"], float(f.get("PRICE_FILTER", {}).get("tickSize", 0)),
                float(f.get("LOT_SIZE", {}).get("stepSize", 0)), float(f.get("LOT_SIZE", {}).get("minQty", 0)),
                float(f.get("MIN_NOTIONAL", {}).get("notional", 0)), s.get("status") == "TRADING")
        return out

    def book(self, symbol: str) -> tuple[float, float]:
        """(best bid, best ask)."""
        b = self._call("GET", "/fapi/v1/ticker/bookTicker", {"symbol": symbol})
        return float(b["bidPrice"]), float(b["askPrice"])

    def mark_prices(self) -> dict[str, float]:
        return {x["symbol"]: float(x["markPrice"]) for x in self._call("GET", "/fapi/v1/premiumIndex")}

    # ---- account
    def equity(self) -> float:
        """The margin balance in USDT (wallet + unrealised P&L)."""
        a = self._call("GET", "/fapi/v2/account", signed=True)
        return float(a["totalMarginBalance"])

    def positions(self) -> dict[str, float]:
        """Signed position size (base units) per symbol with an open position."""
        rows = self._call("GET", "/fapi/v2/positionRisk", signed=True)
        return {r["symbol"]: float(r["positionAmt"]) for r in rows if float(r["positionAmt"]) != 0.0}

    def check_one_way(self) -> None:
        if self._call("GET", "/fapi/v1/positionSide/dual", signed=True).get("dualSidePosition"):
            raise RuntimeError("the account is in hedge mode (dual side positions): switch to one-way mode first")

    def max_leverage(self, symbol: str) -> int:
        rows = self._call("GET", "/fapi/v1/leverageBracket", {"symbol": symbol}, signed=True)
        rows = rows if isinstance(rows, list) else [rows]
        return int(rows[0]["brackets"][0]["initialLeverage"])

    def set_leverage(self, symbol: str, leverage: int) -> None:
        self._call("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": int(leverage)}, signed=True)

    def set_margin_type(self, symbol: str, kind: str = "CROSSED") -> None:
        try:
            self._call("POST", "/fapi/v1/marginType", {"symbol": symbol, "marginType": kind}, signed=True)
        except BinanceError as e:
            if e.code != -4046:                       # -4046: no need to change margin type
                raise

    # ---- orders
    def limit_post_only(self, symbol: str, side: str, qty: float, price: float, reduce_only: bool = False,
                        client_id: str | None = None) -> dict:
        return self._call("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "LIMIT", "timeInForce": "GTX", "quantity": _num(qty),
            "price": _num(price), "reduceOnly": "true" if reduce_only else None, "newClientOrderId": client_id},
            signed=True)

    def market(self, symbol: str, side: str, qty: float, reduce_only: bool = False,
               client_id: str | None = None) -> dict:
        return self._call("POST", "/fapi/v1/order", {
            "symbol": symbol, "side": side, "type": "MARKET", "quantity": _num(qty),
            "reduceOnly": "true" if reduce_only else None, "newClientOrderId": client_id}, signed=True)

    def order(self, symbol: str, order_id: int) -> dict:
        return self._call("GET", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id}, signed=True)

    def cancel(self, symbol: str, order_id: int) -> dict | None:
        try:
            return self._call("DELETE", "/fapi/v1/order", {"symbol": symbol, "orderId": order_id}, signed=True)
        except BinanceError as e:
            if e.code == -2011:                       # unknown order: already filled or cancelled
                return None
            raise

    def cancel_all(self, symbol: str) -> None:
        self._call("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol}, signed=True)


def _num(x: float) -> str:
    """A number as Binance wants it: plain decimal text, no exponent, no trailing zeros."""
    t = format(Decimal(str(x)).normalize(), "f")
    return t
