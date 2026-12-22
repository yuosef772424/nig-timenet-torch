"""HF1 execution: what a trade really earns on 5 m candles, always resolved against the trader.

Vectorised over trades. ``i`` is the decision (open time of candle i), ``j`` the coin, ``side`` +1 / -1."""
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Exec:
    maker: float = 0.0002
    taker: float = 0.0005
    slip: float = 0.0002           # added to every taker fill
    through: float = 0.0001        # the price must trade this far THROUGH a limit to fill it
    alive: int = 3                 # candles a limit stays in the book
    stop_sigma: float = 3.0        # stop distance in sigma of the hold
    target_sigma: float | None = None

    def fees(self, k: float) -> "Exec":
        return replace(self, maker=self.maker * k, taker=self.taker * k, slip=self.slip * k)


JUDGED = Exec()                    # the execution every pre-registered number is read at


def simulate(g: dict, i: np.ndarray, j: np.ndarray, side: np.ndarray, sigma: np.ndarray, bars: int,
             ex: Exec = JUDGED) -> dict[str, np.ndarray]:
    """Net and gross return per trade, ``filled``, the exit candle and the exit kind (0 time-maker, 1 time-taker,
    2 stop, 3 target). A trade whose window leaves the data or meets a hole is not filled."""
    o, h, lo, c = g["o"], g["h"], g["l"], g["c"]
    n = len(i)
    ok = i + bars + ex.alive < len(o)
    last = len(o) - 1

    def at(a: np.ndarray, k: np.ndarray) -> np.ndarray:
        return a[np.minimum(k, last), j]

    limit = c[i - 1, j]
    fill = np.full(n, -1)
    for k in range(ex.alive):
        worst = np.where(side > 0, at(lo, i + k), -at(h, i + k))
        hit = worst < side * limit - ex.through * limit
        fill = np.where((fill < 0) & hit, i + k, fill)
    ok &= (fill >= 0) & np.isfinite(limit) & np.isfinite(sigma)
    dist = ex.stop_sigma * sigma * np.sqrt(bars)
    stop = limit * (1 - side * dist)
    target = None if ex.target_sigma is None else limit * (1 + side * ex.target_sigma * sigma * np.sqrt(bars))
    price, when, kind, fee = np.full(n, np.nan), i + bars, np.full(n, -1), np.zeros(n)
    for k in range(bars):
        t = i + k
        live = ok & (kind < 0) & (t >= fill)
        lows, highs, op = at(lo, t), at(h, t), at(o, t)
        bad = np.where(side > 0, lows <= stop, highs >= stop) & live
        # a gap through the stop pays the open; on the fill candle the open came before the fill
        gap = np.where(t > fill, np.where(side > 0, np.minimum(op, stop), np.maximum(op, stop)), stop)
        price, when = np.where(bad, gap, price), np.where(bad, t, when)
        kind, fee = np.where(bad, 2, kind), np.where(bad, ex.taker + ex.slip, fee)
        if target is not None:
            good = live & ~bad & (t > fill) & np.where(side > 0, highs > target * (1 + ex.through),
                                                       lows < target * (1 - ex.through))
            price, when = np.where(good, target, price), np.where(good, t, when)
            kind, fee = np.where(good, 3, kind), np.where(good, ex.maker, fee)
    e = i + bars
    out = at(c, e - 1)
    for k in range(ex.alive):                                                  # the exit limit
        best = np.where(side > 0, at(h, e + k), -at(lo, e + k))
        hit = ok & (kind < 0) & (best > side * out + ex.through * out)
        price, when = np.where(hit, out, price), np.where(hit, e + k, when)
        kind, fee = np.where(hit, 0, kind), np.where(hit, ex.maker, fee)
    late = ok & (kind < 0)
    price, when = np.where(late, at(o, e + ex.alive), price), np.where(late, e + ex.alive, when)
    kind, fee = np.where(late, 1, kind), np.where(late, ex.taker + ex.slip, fee)
    gross = side * (price / limit - 1)
    ok &= np.isfinite(gross)
    return {"net": np.where(ok, gross - ex.maker - fee, 0.0), "gross": np.where(ok, gross, 0.0), "filled": ok,
            "exit": when, "kind": np.where(ok, kind, -1)}


def taker_gross(g: dict, i: np.ndarray, j: np.ndarray, side: np.ndarray, bars: int, delay: int = 0) -> np.ndarray:
    """Return of buying the open ``delay`` candles after the decision and leaving ``bars`` later; no cost, no stop."""
    o, last = g["o"], len(g["o"]) - 1
    a, b = np.clip(i + delay, 0, last), np.clip(i + delay + bars, 0, last)
    return side * (o[b, j] / o[a, j] - 1)
