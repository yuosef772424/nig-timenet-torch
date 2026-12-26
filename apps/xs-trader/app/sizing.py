"""Which coins a choice (model, side, share of the coins) trades, and how large each picked trade is: the same rules for today's trades
(``desk.py``) and for past days (``past.py``)."""
from itertools import zip_longest

import numpy as np

from . import engine as E
from .exchange import cut, smallest
from .models import ALL, DAILY, LEANS, SIDES, TIMED, TOGETHER, sides

CHOICE = {"model": "master", "side": "both", "share": 10.0}        # ``share``: % of the coins on each side; 0: the best coin alone
OLD = {"both": ("master", "both", 10.0), "nominees": (ALL, "buy", 5.0), "buy5": ("master", "buy", 5.0), "panel5": ("panel", "buy", 5.0),
       "ir5": ("ir", "buy", 5.0), "panel8": ("panel8", "buy", 10.0)}   # the names of earlier versions


def valid(d: dict) -> dict:
    """The choice in ``d``, or a ``ValueError``."""
    model, side, share = str(d["model"]), str(d["side"]), float(d["share"])
    if (model not in DAILY and model not in TIMED and model != ALL) or side not in sides(model) or not 0 <= share <= 100:
        raise ValueError("اختيار غير معروف للنموذج أو الاتجاه أو النسبة")
    return {"model": model, "side": side, "share": share}


def lean(coins: list[dict], model: str) -> float:
    """The share of the coins that a model that leans calls up today."""
    up = [r["up"][model] for r in coins if model in r.get("up", {})]
    return float(np.mean(up)) if up else 0.5


def choose(coins: list[dict], model: str, side: str, share: float) -> list[dict]:
    """The day's trades: of every named model the ``share`` % strongest coins are bought, the weakest sold, at least one. ``both``: a
    beta-neutral book by 1 / volatility; a model that leans instead takes as many trades in all and buys the share of them that it
    calls up, in equal amounts (Round LOSS080). One side alone: equal amounts, a fifth of the capital in all. Of the sells the
    riskiest fifth is dropped. ``by``: the models that nominate the coin; ``turn``: which goes first (it takes from every model in
    turn)."""
    names, two, lists = TOGETHER if model == ALL else (model,), side == "both", {}
    for n in DAILY:
        leans = two and n in LEANS
        able = (r for r in coins if n in r["at"] and (not two or leans or r["vol"] and r["beta"] is not None))
        order = sorted(able, key=lambda r, n=n: r["at"][n])
        k = max(1, int(round(len(order) * (share / 100))))
        if leans:                                                  # twice as many, shared as it sees the market
            total = min(2 * k, len(order))
            each = {1: int(round(total * lean(coins, n))), -1: 0}
            each[-1] = total - each[1]
        else:
            k = min(k, len(order) // 2) if two else k
            each = {1: k, -1: k}
        for q in SIDES[side]:                                      # coin -> its place in the list, the strongest first
            lists[n, q] = {r["coin"]: i for i, r in enumerate((order[::-1] if q > 0 else order)[:each[q]])}
    mine = [r for r in coins if any(n in r["at"] for n in names)]
    turn = np.array([max((-lists[n, q][r["coin"]] for n, q in lists if n in names and r["coin"] in lists[n, q]), default=-np.inf)
                     for r in mine])
    w, picked = np.zeros(len(mine)), np.flatnonzero(turn > -np.inf)
    if two and model in LEANS:
        buys, sells = set(lists[model, 1]), set(lists[model, -1])
        w = np.array([1.0 if r["coin"] in buys else -1.0 if r["coin"] in sells else 0.0 for r in mine])
        w /= max(len(buys) + len(sells), 1)
    elif two and len(picked):
        order = sorted((i for i, r in enumerate(mine) if r["vol"] and r["beta"] is not None), key=lambda i: mine[i]["at"][model])
        w = E.book(np.array(order), len(lists[model, 1]), *(np.array([r[k] or np.nan for r in mine], float) for k in ("vol", "beta")))
    elif len(picked):
        w[picked] = SIDES[side][0] / len(picked)
    cut_, dropped = E.drop_riskiest(w, np.array([np.nan if r["risk"] is None else r["risk"] for r in mine], float))
    out = []
    for r, before, now, gone, t in zip(mine, w.tolist(), cut_.tolist(), dropped.tolist(), turn.tolist(), strict=True):
        by = [n for n in (names if model == ALL else DAILY) if r["coin"] in lists.get((n, 1 if before > 0 else -1), ())] if before else []
        out.append(r | {"weight": now, "plain": before, "dropped": gone, "by": by, "turn": len(by) / 10 + t if before else -1e9,
                        "against": bool(before) and (r["at"].get("master", .5) <= .1 if before > 0 else r["at"].get("master", .5) >= .9)})
    return sorted(out, key=lambda r: (-r["turn"], -max(r["at"].get(n, 0) for n in names)))


def size(offer: dict, picks: list[str], day: str, cap: float, lots: list[dict], quotes: dict, rules: dict, set_: dict) -> dict:
    """``offer``: the day's signal by coin; ``lots``: the open trades (``coin day side usdt used``: what was wanted, what is at
    work). Returns one row for each pick, with ``why`` where it is not entered."""
    timed = TIMED.get(set_["model"])
    parts = timed.span if timed else E.HOLD                            # so many groups of trades are open at a time
    top, rows, slip = cap * set_["max_trade_pct"] / 100, [], set_["slip_pct"] / 100
    can = [c for c in offer if c in rules and min(quotes.get(c, (0,)))]
    floor = {c: smallest(rules[c], quotes[c][0], slip) * quotes[c][0] for c in can}
    # a small capital: the model's own amounts are too small for the exchange in more than one trade of ten
    few = np.mean([cap / parts * abs(offer[c]["weight"]) < v for c, v in floor.items()] or [0]) > 0.1
    small = bool(set_["small"] and not set_["fixed_usdt"] and few)
    if small:
        top = max(top, 2 * min(floor.values()))                    # not the few coins whose smallest order is large
    today, held = {x["coin"] for x in lots if x["day"] == day}, {(x["coin"], x["side"]) for x in lots}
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
            elif c in today:
                why = "دخلتها من هذه الإشارة" if timed else "دخلتها اليوم"
            elif (c, -side) in held:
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
    if set_["side"] != "both" or set_["model"] in LEANS:
        gross = min(gross, 1.0)                                    # nothing hedges it: 31 to 65 % of fall at 1 x on 2022-2026
    room, order = cap * gross - used, sorted(good, key=lambda r: -abs(offer[r["coin"]]["weight"]))
    if small:                                                      # a part of it each time: the strongest, in turn from both sides
        room = min(room, cap * gross / parts - sum(x["usdt"] for x in lots if x["day"] == day))
        strong = [sorted((r for r in good if r["side"] == q), key=lambda r: -offer[r["coin"]]["turn"]) for q in (1, -1)]
        order = [r for pair in zip_longest(*strong) for r in pair if r]
    for r in order:
        if r["usdt"] > room:
            r["why"] = "خارج ميزانية اليوم" if small else "تتجاوز الحد الأقصى للحجم الكلي"
        else:
            room -= r["usdt"]
    return {"rows": rows, "small": small, "gross": gross, "used": used}
