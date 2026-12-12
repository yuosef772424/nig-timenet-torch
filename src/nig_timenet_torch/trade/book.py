"""PURPOSE: The E5 book as pure functions for live trading: the split sides of one timestamp, the model size, the open
    cohorts (one per bar, held ``hold`` bars) and their netting into one signed target notional per coin.
TAGS: e5 book, split book, cohorts, hold 5 bars, netting, target notional, live trading, sizing
PITFALLS: the side rule is ``readers/books_side.sides(.., "split")``: percent rank within the timestamp > 0.975 AND the
    right sign, so on 23 coins only the top (long) and bottom (short) coin trade; the size is
    w = clip(s_ref / s, w_lo, w_hi) with s = exp(difficulty) and s_ref the mean s over a trailing window (the
    backtest used the test fold's mean, which a live run cannot know); a cohort is dropped once it is ``hold`` bars
    old, so a target is the sum of at most ``hold`` cohorts; no network, no exchange types here.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

__all__ = ["Cohort", "split_sides", "model_weights", "leg_notional", "add_cohort", "expire", "net_targets"]


@dataclass(frozen=True)
class Cohort:
    """One trade of the book: entered at the close of bar ``entry`` (UTC ISO text), ``side`` +1 / -1, ``notional`` in
    USDT (>0), closed ``hold`` bars later."""
    entry: str
    coin: str
    side: int
    notional: float

    def to_json(self) -> dict:
        return asdict(self)


def split_sides(margin: pd.Series, cut: float = 0.975) -> pd.Series:
    """+1 / -1 / 0 per coin of ONE timestamp (index = coin): long where the percent rank of the margin is above
    ``cut`` and the margin is > 0, short where the percent rank of -margin is above ``cut`` and the margin < 0."""
    m = margin.astype(float)
    up, down = m.rank(pct=True), (-m).rank(pct=True)
    side = np.where((up > cut) & (m > 0), 1, np.where((down > cut) & (m < 0), -1, 0))
    return pd.Series(side, index=margin.index, dtype=int)


def model_weights(difficulty: pd.Series, s_ref: float, lo: float = 0.2, hi: float = 5.0) -> pd.Series:
    """w = clip(s_ref / s, lo, hi), s = exp(difficulty): the backtest's size, larger where the model expects a calmer
    sample."""
    s = np.exp(difficulty.astype(float))
    return (s_ref / s).clip(lo, hi)


def leg_notional(w: float, base: float, floor: float, cap: float) -> float:
    """USDT of one leg: ``base`` x w, at least the exchange's minimum ``floor`` and at most ``cap``."""
    return float(min(max(base * w, floor), cap))


def add_cohort(cohorts: list[Cohort], entry: str, sides: pd.Series, notionals: dict[str, float]) -> list[Cohort]:
    """The open cohorts plus the trades of bar ``entry`` (a coin without a notional, e.g. one the exchange cannot
    trade at this size, is left out). A bar that is already in the list is not added twice."""
    if any(c.entry == entry for c in cohorts):
        return list(cohorts)
    new = [Cohort(entry, coin, int(s), float(notionals[coin])) for coin, s in sides.items()
           if s != 0 and coin in notionals]
    return list(cohorts) + new


def expire(cohorts: list[Cohort], now_bar: pd.Timestamp, bar: pd.Timedelta, hold: int) -> list[Cohort]:
    """The cohorts still open at the close of ``now_bar``: one entered at bar t is closed at t + hold bars."""
    return [c for c in cohorts if pd.Timestamp(c.entry) + hold * bar > now_bar]


def net_targets(cohorts: list[Cohort]) -> dict[str, float]:
    """Signed USDT target per coin: the sum of side x notional over the open cohorts (long and short cohorts of one
    coin cancel)."""
    out: dict[str, float] = {}
    for c in cohorts:
        out[c.coin] = out.get(c.coin, 0.0) + c.side * c.notional
    return {k: v for k, v in out.items() if abs(v) > 1e-9}
