"""excursions: how far the price went up and down within the horizon, and where it closed.

PURPOSE:  Target column with outputs `up` = log(max high[t+1..t+h] / close[t]), `down` = log(min low[t+1..t+h] /
          close[t]) and `close` = log(close[t+h] / close[t]); entry = the close at the anchor. NaN past the coin's end.
TAGS:     target, excursion, high low range, max favourable, max adverse, horizon, look future, column, P4
PITFALLS: look="future" (bars t+1..t+h and the close at t); `up` can be negative and `down` positive when the whole
          window stays on one side of the entry close (a gap), the signs are not forced; a non-positive price gives NaN.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.future_window import forward_at, forward_reduce

OUTPUTS = ("up", "down", "close")


@dataclass(frozen=True)
class ExcursionsParams:
    horizon: int


@COLUMNS.register("excursions", params=ExcursionsParams, description="log up / down / close excursion over h bars",
                  outputs=lambda p: OUTPUTS, kinds=lambda p: ("target",) * len(OUTPUTS), warmup=lambda p: 0,
                  look="future", horizon=lambda p: p.horizon)
def excursions(bars: Bars, p: ExcursionsParams) -> np.ndarray:
    c = bars["close"]
    top, bottom = forward_reduce(bars["high"], p.horizon, np.max), forward_reduce(bars["low"], p.horizon, np.min)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.stack([np.log(top / c), np.log(bottom / c), np.log(forward_at(c, p.horizon) / c)], axis=1)
    return np.where(np.isfinite(out), out, np.nan)
