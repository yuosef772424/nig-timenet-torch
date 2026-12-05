"""log_moves: the log moves of a bar's open, high, low and close against the previous close.

PURPOSE:  Column `log_moves`: outputs o, h, l, c = log(open / close_prev), log(high / close_prev),
          log(low / close_prev), log(close / close_prev), kind log_return, warmup 1 (no previous close on bar 0).
TAGS:     column, log return, previous close, price channels, per-bar normalised, past, component
PITFALLS: NaN on the first bar and wherever a price is not positive (log of a non-positive ratio); the previous
          close is the previous ROW of the frame, so a gap shows up as one big move (qc `after_gap`).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.store.columns import COLUMNS, Bars

OUTPUTS = ("o", "h", "l", "c")
_PRICES = OHLCV_COLUMNS[:4]   # open, high, low, close in the schema's order, matched to OUTPUTS


@dataclass(frozen=True)
class LogMovesParams:
    pass


@COLUMNS.register("log_moves", params=LogMovesParams, description="log(open|high|low|close / previous close)",
                  outputs=lambda p: OUTPUTS, kinds=lambda p: ("log_return",) * len(OUTPUTS),
                  warmup=lambda p: 1, look="past")
def log_moves(bars: Bars, p: LogMovesParams) -> np.ndarray:
    prev = np.r_[np.nan, bars[_PRICES[3]][:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.stack([np.log(bars[c] / prev) for c in _PRICES], axis=1)
    out[~np.isfinite(out)] = np.nan
    return out
