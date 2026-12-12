"""PURPOSE: Turn signed USDT targets per coin into exchange orders and fill them: the order plan (pure), the leverage
    that fits the targets, a maker-first executor for Binance and a paper venue that simulates fills.
TAGS: order plan, reconcile positions, min notional, step size, leverage, post only, maker first, taker fallback,
    paper trading, reduce only, cross margin
PITFALLS: a position that changes sign is first closed (reduce-only) and then opened, so a reduce-only order never
    opens; an opening order below the symbol's minimum notional or quantity is skipped (listed in ``skipped``), a
    reducing one is always sent (reduce-only orders are exempt); the leverage is the LOWEST that fits the gross target
    in ``margin_use`` of the equity, capped (it decides the margin posted and the liquidation distance, not the P&L of
    a given notional); the paper venue fills at the mark price plus the maker fee, so it is optimistic about fills.
"""

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from nig_timenet_torch.trade.binance import Binance, BinanceError, SymbolRules, round_step

__all__ = ["Order", "Fill", "plan_orders", "needed_leverage", "LiveVenue", "PaperVenue", "MAKER_FEE", "TAKER_FEE"]

MAKER_FEE, TAKER_FEE = 0.0002, 0.0005        # Binance USD-M VIP 0, a side


@dataclass(frozen=True)
class Order:
    symbol: str
    side: str            # BUY / SELL
    qty: float
    reduce_only: bool


@dataclass
class Fill:
    order: Order
    qty: float = 0.0
    price: float = 0.0
    maker_qty: float = 0.0
    errors: list = field(default_factory=list)

    def to_json(self) -> dict:
        d = asdict(self)
        d["order"] = asdict(self.order)
        return d


def plan_orders(targets: dict[str, float], positions: dict[str, float], prices: dict[str, float],
                rules: dict[str, SymbolRules], max_open: float = math.inf) -> tuple[list[Order], dict[str, str]]:
    """(orders, {symbol: why skipped}) that move ``positions`` (signed base units) to ``targets`` (signed USDT at
    ``prices``). Closing and reducing orders come first in the list (they free margin). An opening that the step
    size rounds below the exchange minimum is rounded UP to the smallest allowed quantity if that is at most
    ``max_open`` USDT; otherwise it is skipped."""
    closes, opens, skipped = [], [], {}
    for sym in sorted(set(targets) | set(positions)):
        cur, px, r = positions.get(sym, 0.0), prices.get(sym), rules.get(sym)
        if px is None or r is None or px <= 0:
            skipped[sym] = "no price or no symbol rules"
            continue
        tgt = targets.get(sym, 0.0) / px
        if cur != 0 and (tgt == 0 or math.copysign(1, tgt) != math.copysign(1, cur)):
            q = round_step(abs(cur), r.step)
            if q > 0:
                closes.append(Order(sym, "SELL" if cur > 0 else "BUY", q, True))
            cur = 0.0
        delta = tgt - cur
        if abs(delta) * px < 1e-6:
            continue
        side = "BUY" if delta > 0 else "SELL"
        if cur != 0 and abs(tgt) < abs(cur):                      # reducing, same sign
            q = round_step(abs(delta), r.step)
            if q > 0:
                closes.append(Order(sym, side, q, True))
            continue
        if not r.trading:
            skipped[sym] = "symbol not trading"
            continue
        q = round_step(abs(delta), r.step)
        if q < r.min_qty or q * px < r.min_notional:
            up = round_step(max(r.min_qty, r.min_notional / px), r.step, up=True)
            if up * px < r.min_notional:          # the mark moved under the rounding: one more step
                up = round_step(up + r.step, r.step)
            if up * px > max_open:
                skipped[sym] = (f"opening {q * px:.2f} USDT is below the minimum ({r.min_notional} USDT / "
                                f"{r.min_qty}) and the smallest allowed {up * px:.2f} USDT is above {max_open}")
                continue
            q = up
        opens.append(Order(sym, side, q, False))
    return closes + opens, skipped


def needed_leverage(gross: float, equity: float, margin_use: float = 0.5, cap: int = 20) -> int:
    """The lowest whole leverage at which ``gross`` USDT of positions need at most ``margin_use`` of ``equity`` as
    initial margin, at least 1 and at most ``cap``."""
    if equity <= 0:
        return cap
    return int(max(1, min(cap, math.ceil(gross / (equity * margin_use)))))


class LiveVenue:
    """Fills orders on Binance maker-first: a post-only limit at the best bid (buy) / ask (sell), re-quoted every
    ``wait_s`` seconds, up to ``deadline_s``; what is left then goes as a market order when ``taker_fallback``."""

    def __init__(self, api: Binance, wait_s: float = 45.0, deadline_s: float = 900.0, taker_fallback: bool = True,
                 log=print, sleep=time.sleep, clock=time.monotonic):
        self.api, self.wait_s, self.deadline_s, self.taker_fallback = api, wait_s, deadline_s, taker_fallback
        self.log, self.sleep, self.clock = log, sleep, clock

    def rules(self):
        return self.api.rules()

    def prices(self):
        return self.api.mark_prices()

    def positions(self):
        return self.api.positions()

    def equity(self):
        return self.api.equity()

    def set_leverage(self, symbol: str, leverage: int) -> None:
        """Cross margin, and ``leverage`` clamped to the symbol's own maximum (its first leverage bracket)."""
        cap = getattr(self, "_max_lev", {})
        if symbol not in cap:
            cap[symbol] = self.api.max_leverage(symbol)
            self._max_lev = cap
        self.api.set_margin_type(symbol, "CROSSED")
        self.api.set_leverage(symbol, min(int(leverage), cap[symbol]))

    def _fill_one(self, o: Order, rules: dict[str, SymbolRules]) -> Fill:
        r, f = rules[o.symbol], Fill(o)
        left, start, cost = o.qty, self.clock(), 0.0
        while left > 0 and self.clock() - start < self.deadline_s:
            bid, ask = self.api.book(o.symbol)
            px = round_step(bid if o.side == "BUY" else ask, r.tick)
            if o.side == "SELL" and px < ask:                     # rounding down a sell price could cross
                px = round_step(px + r.tick, r.tick)
            try:
                placed = self.api.limit_post_only(o.symbol, o.side, left, px, o.reduce_only)
            except BinanceError as e:
                f.errors.append(str(e))
                if e.code in (-5022, -2021):                      # post-only would trade now: re-quote
                    self.sleep(1.0)
                    continue
                break
            if placed.get("status") == "EXPIRED":                 # GTX that would have traded: re-quote at once
                self.sleep(1.0)
                continue
            self.sleep(self.wait_s)
            got = self.api.order(o.symbol, placed["orderId"])
            if got.get("status") not in ("FILLED",):
                self.api.cancel(o.symbol, placed["orderId"])
                got = self.api.order(o.symbol, placed["orderId"])
            q = float(got.get("executedQty", 0))
            if q > 0:
                cost += q * float(got.get("avgPrice") or px)
                f.qty += q
                f.maker_qty += q
                left = round_step(o.qty - f.qty, r.step)
        if left > 0 and self.taker_fallback:
            try:
                got = self.api.market(o.symbol, o.side, left, o.reduce_only)
                q = float(got.get("executedQty", 0) or left)
                cost += q * float(got.get("avgPrice") or 0.0)
                f.qty += q
            except BinanceError as e:
                f.errors.append(str(e))
        f.price = cost / f.qty if f.qty else 0.0
        return f

    def execute(self, orders: list[Order], rules: dict[str, SymbolRules]) -> list[Fill]:
        """Reducing orders first (all in parallel), then the opening ones (in parallel)."""
        fills = []
        for group in ([o for o in orders if o.reduce_only], [o for o in orders if not o.reduce_only]):
            if group:
                with ThreadPoolExecutor(max_workers=len(group)) as pool:
                    fills += list(pool.map(lambda o: self._fill_one(o, rules), group))
        return fills


class PaperVenue:
    """A simulated account (``state``: a dict persisted by the bot): orders fill at once at the mark price with the
    maker fee; equity = cash + unrealised P&L at the mark. Rules and prices come from the real public API."""

    def __init__(self, public: Binance, state: dict, start_cash: float = 10.0):
        self.public, self.state = public, state
        state.setdefault("cash", start_cash)
        state.setdefault("pos", {})                # symbol -> {"qty", "entry"}
        self._prices: dict[str, float] = {}

    def rules(self):
        return self.public.rules()

    def prices(self):
        self._prices = self.public.mark_prices()
        return self._prices

    def positions(self):
        return {s: p["qty"] for s, p in self.state["pos"].items() if p["qty"] != 0}

    def equity(self):
        px = self._prices or self.prices()
        return self.state["cash"] + sum(p["qty"] * (px.get(s, p["entry"]) - p["entry"])
                                        for s, p in self.state["pos"].items())

    def set_leverage(self, symbol: str, leverage: int) -> None:
        self.state.setdefault("leverage", {})[symbol] = leverage

    def execute(self, orders: list[Order], rules) -> list[Fill]:
        px, fills = self._prices or self.prices(), []
        for o in orders:
            p = px[o.symbol]
            q = o.qty if o.side == "BUY" else -o.qty
            pos = self.state["pos"].setdefault(o.symbol, {"qty": 0.0, "entry": p})
            self.state["cash"] -= abs(q) * p * MAKER_FEE
            if pos["qty"] != 0 and math.copysign(1, q) != math.copysign(1, pos["qty"]):     # reducing
                closed = min(abs(q), abs(pos["qty"])) * math.copysign(1, pos["qty"])
                self.state["cash"] += closed * (p - pos["entry"])
                pos["qty"] = round(pos["qty"] + q, 12)
                if pos["qty"] == 0:
                    pos["entry"] = p
            else:
                new = pos["qty"] + q
                pos["entry"] = (pos["entry"] * pos["qty"] + p * q) / new if new else p
                pos["qty"] = round(new, 12)
            fills.append(Fill(o, o.qty, p, o.qty))
        self.state["pos"] = {s: v for s, v in self.state["pos"].items() if v["qty"] != 0}
        return fills
