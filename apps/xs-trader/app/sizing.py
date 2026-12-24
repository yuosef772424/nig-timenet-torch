"""How large each picked trade is: the same rules for today's trades (``desk.py``) and for past days (``past.py``)."""
from itertools import zip_longest

import numpy as np

from . import engine as E
from .exchange import cut, smallest
from .older import NAMES, SPAN, TOP

# what is traded -> whose nominations; ``both`` is the whole book of MASTER, buys and sells
STRATEGIES = {"both": (), "nominees": ("master", "panel", "ir"), "buy5": ("master",), "panel5": ("panel",), "ir5": ("ir",)}
TIMING = "panel8"                                                  # PANEL's own rule (``older.timing``): no daily list and no target
RULES = (*STRATEGIES, TIMING)


def table(p: dict, coins: list[str], more: dict[str, dict], every: bool) -> list[dict]:
    """One row a coin, the strongest of MASTER first: MASTER's numbers (none where it does not judge the coin) and the standing with
    the two older models. ``every``: all judged coins, else only those a strategy can trade."""
    out = []
    for j in np.argsort(-np.nan_to_num(p["score"], nan=-1), kind="stable"):
        old = more.get(coins[j], {})
        if (p["universe"][j] if every else p["weight"][j]) or max(old.values(), default=0) >= TOP:
            own = {k: round(float(p[k][j]), 4) if np.isfinite(p[k][j]) else None for k in ("score", "risk")}
            out.append({"coin": coins[j], **own, **old, "dropped": bool(p["dropped"][j]),
                        **{k: float(p[k][j]) for k in ("weight", "plain", "atr", "close")}})
    return out


def choose(coins: list[dict], strategy: str) -> list[dict]:
    """The day's trades by ``strategy``, each with the models that nominate it (``by``). ``both``: as MASTER weighs them. The others only
    buy, in equal amounts, a fifth of the capital in all: the top 5 % of one model (of MASTER: the stronger half of its buys), or of any
    of the three. They come first, by their place in their model's list, so that a small capital takes from every model in turn."""
    buys = sorted((r for r in coins if r["weight"] > 0), key=lambda r: -r["score"])
    lists = {"master": buys[:max(1, len(buys) // 2)],
             **{n: sorted((r for r in coins if r.get(n, 0) >= TOP), key=lambda r, n=n: -r[n]) for n in NAMES}}
    place = {n: {r["coin"]: i for i, r in enumerate(v)} for n, v in lists.items()}
    coins = [r | {"by": [n for n in place if r["coin"] in place[n]]} for r in coins]
    if strategy == "both":
        return coins
    turn = {}
    for r in coins:
        at = [place[n][r["coin"]] for n in STRATEGIES[strategy] if n in r["by"]]
        if at:
            turn[r["coin"]] = len(r["by"]) / 10 - min(at)
    out = [r | {"weight": 1 / len(turn) if r["coin"] in turn else 0.0, "plain": 0.0, "dropped": False, "turn": turn.get(r["coin"], -1e9),
                "against": r["weight"] < 0 or bool(r.get("dropped"))} for r in coins]
    return sorted(out, key=lambda r: -r["turn"])


def strength(r: dict, side: int) -> float:
    return r["turn"] if "turn" in r else side * r["score"]


def size(offer: dict, picks: list[str], day: str, cap: float, lots: list[dict], quotes: dict, rules: dict, set_: dict) -> dict:
    """``offer``: the day's signal by coin; ``lots``: the open trades (``coin day side usdt used``: what was wanted, what is at
    work). Returns one row for each pick, with ``why`` where it is not entered."""
    timed = set_["strategy"] == TIMING
    parts = SPAN if timed else E.HOLD                              # so many groups of trades are open at a time
    top, rows, slip = cap * set_["max_trade_pct"] / 100, [], set_["slip_pct"] / 100
    can = [c for c in offer if c in rules and min(quotes.get(c, (0,)))]
    floor = {c: smallest(rules[c], quotes[c][0], slip) * quotes[c][0] for c in can}
    # a small capital: the model's own amounts are too small for the exchange in more than one trade of ten
    few = np.mean([cap / parts * abs(offer[c]["weight"]) < v for c, v in floor.items()] or [0]) > 0.1
    small = bool(set_["small"] and not set_["fixed_usdt"] and few)
    if small:
        top = max(top, 2 * min(floor.values()))                    # not the few coins whose smallest order is large
    for side in (1, -1):
        leg = [c for c in picks if offer[c]["weight"] * side > 0]
        whole = sum(abs(r["weight"]) for r in offer.values() if r["weight"] * side > 0)
        mine = sum(abs(offer[c]["weight"]) for c in leg)
        for c in leg:
            r, why, quote = offer[c], "", quotes.get(c)
            usdt = min(top, set_["fixed_usdt"] or cap / parts * abs(r["weight"]) * whole / mine)
            row = {"coin": c, "side": side, "usdt": 0.0, "price": 0.0, "target": 0.0, "qty": 0.0, "why": ""}
            if c not in rules or not quote or not min(quote):
                why = "غير متاحة للتداول"
            elif any(x["coin"] == c and x["day"] == day for x in lots):
                why = "دخلتها من هذه الإشارة" if timed else "دخلتها اليوم"
            elif any(x["coin"] == c and x["side"] != side for x in lots):
                why = "لديك صفقة مفتوحة بالاتجاه المعاكس"
            else:
                price, least = quote[1] if side > 0 else quote[0], smallest(rules[c], quote[0], slip)
                qty = least if small else float(cut(min(usdt / price, rules[c]["max_qty"]), rules[c]["step"]))
                target = 0.0 if timed else price + side * E.TARGET * r["atr"]
                row |= {"usdt": qty * price, "price": price, "target": target, "qty": qty, "moved": (price / r["close"] - 1) * 100}
                if small and qty * price > top:
                    why = f"أقل مبلغ لها ({qty * price:.0f} USDT) كبير على رأس مالك"
                elif qty < least:
                    why = f"المبلغ {usdt:.1f} أقل من حد المنصة ({least * price:.1f} USDT)"
                elif target <= 0 and not timed:
                    why = "هدف الربح غير ممكن"
            rows.append(row | {"why": why})
    good = [r for r in rows if not r["why"]]
    used, gross = sum(x["used"] for x in lots), set_["small_gross"] if small else set_["max_gross"]
    if set_["strategy"] != "both":
        gross = min(gross, 1.0)                                    # nothing hedges it: 31 to 65 % of fall at 1 x on 2022-2026
    room, order = cap * gross - used, sorted(good, key=lambda r: -abs(offer[r["coin"]]["weight"]))
    if small:                                                      # a part of it each time: the strongest, in turn from both sides
        room = min(room, cap * gross / parts - sum(x["usdt"] for x in lots if x["day"] == day))
        strong = [sorted((r for r in good if r["side"] == q), key=lambda r, q=q: -strength(offer[r["coin"]], q)) for q in (1, -1)]
        order = [r for pair in zip_longest(*strong) for r in pair if r]
    for r in order:
        if r["usdt"] > room:
            r["why"] = "خارج ميزانية اليوم" if small else "تتجاوز الحد الأقصى للحجم الكلي"
        else:
            room -= r["usdt"]
    return {"rows": rows, "small": small, "gross": gross, "used": used}
