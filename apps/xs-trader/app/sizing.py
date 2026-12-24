"""How large each picked trade is: the same rules for today's trades (``desk.py``) and for past days (``past.py``)."""
from itertools import zip_longest

import numpy as np

from . import engine as E
from .exchange import cut, smallest


def choose(coins: list[dict], strategy: str) -> list[dict]:
    """The day's trades by ``strategy``: ``both`` as the model weighs them; ``buy5``: only the stronger half of its buys (the
    top 5 % of all judged coins) in equal amounts, a fifth of the capital in all."""
    if strategy != "buy5":
        return coins
    buys = sorted((r for r in coins if r["weight"] > 0), key=lambda r: -r["score"])
    top = {r["coin"] for r in buys[:max(1, len(buys) // 2)]}
    return [r | {"weight": 1 / len(top) if r["coin"] in top else 0.0, "plain": 0.0, "dropped": False} for r in coins]


def size(offer: dict, picks: list[str], day: str, cap: float, lots: list[dict], quotes: dict, rules: dict, set_: dict) -> dict:
    """``offer``: the day's signal by coin; ``lots``: the open trades (``coin day side usdt used``: what was wanted, what is at
    work). Returns one row for each pick, with ``why`` where it is not entered."""
    top, rows, slip = cap * set_["max_trade_pct"] / 100, [], set_["slip_pct"] / 100
    can = [c for c in offer if c in rules and min(quotes.get(c, (0,)))]
    floor = {c: smallest(rules[c], quotes[c][0], slip) * quotes[c][0] for c in can}
    # a small capital: the model's own amounts are too small for the exchange in more than one trade of ten
    few = np.mean([cap / E.HOLD * abs(offer[c]["weight"]) < v for c, v in floor.items()] or [0]) > 0.1
    small = bool(set_["small"] and not set_["fixed_usdt"] and few)
    if small:
        top = max(top, 2 * min(floor.values()))                    # not the few coins whose smallest order is large
    for side in (1, -1):
        leg = [c for c in picks if offer[c]["weight"] * side > 0]
        whole = sum(abs(r["weight"]) for r in offer.values() if r["weight"] * side > 0)
        mine = sum(abs(offer[c]["weight"]) for c in leg)
        for c in leg:
            r, why, quote = offer[c], "", quotes.get(c)
            usdt = min(top, set_["fixed_usdt"] or cap / E.HOLD * abs(r["weight"]) * whole / mine)
            row = {"coin": c, "side": side, "usdt": 0.0, "price": 0.0, "target": 0.0, "qty": 0.0, "why": ""}
            if c not in rules or not quote or not min(quote):
                why = "غير متاحة للتداول"
            elif any(x["coin"] == c and x["day"] == day for x in lots):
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
    used, gross = sum(x["used"] for x in lots), set_["small_gross"] if small else set_["max_gross"]
    if set_["strategy"] == "buy5":
        gross = min(gross, 1.0)                                    # nothing hedges it: it fell 31 % at 1 x on 2022-2026
    room, order = cap * gross - used, sorted(good, key=lambda r: -abs(offer[r["coin"]]["weight"]))
    if small:                                                      # a fifth of it each day: the strongest, in turn from both sides
        room = min(room, cap * gross / E.HOLD - sum(x["usdt"] for x in lots if x["day"] == day))
        strong = [sorted((r for r in good if r["side"] == q), key=lambda r, q=q: -q * offer[r["coin"]]["score"]) for q in (1, -1)]
        order = [r for pair in zip_longest(*strong) for r in pair if r]
    for r in order:
        if r["usdt"] > room:
            r["why"] = "خارج ميزانية اليوم" if small else "تتجاوز الحد الأقصى للحجم الكلي"
        else:
            room -= r["usdt"]
    return {"rows": rows, "small": small, "gross": gross, "used": used}
