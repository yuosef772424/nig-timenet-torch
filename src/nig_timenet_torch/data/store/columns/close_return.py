"""close_return: the log return from the anchor close to the close `horizon` bars later.

PURPOSE:  Target column `close_return` = log(close[t+h] / close[t]); entry price = the close of the anchor bar
          (owner 2026-12-05). NaN where t+h leaves the coin.
TAGS:     target, close return, log return, horizon, look future, entry price, column, P4
PITFALLS: look="future": never an input, the value at t uses bars t+1..t+h and the close at t; log of the ratio, so
          `exp(y) - 1` equals the "return" target mode of data.targets for close; a bar with close <= 0 gives NaN.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store.columns import COLUMNS, Bars
from nig_timenet_torch.data.store.future_window import forward_at


@dataclass(frozen=True)
class CloseReturnParams:
    horizon: int


@COLUMNS.register("close_return", params=CloseReturnParams, description="log(close[t+h] / close[t]), the target",
                  outputs=lambda p: ("close_return",), kinds=lambda p: ("target",), warmup=lambda p: 0,
                  look="future", horizon=lambda p: p.horizon)
def close_return(bars: Bars, p: CloseReturnParams) -> np.ndarray:
    c = bars["close"]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(forward_at(c, p.horizon) / c)
    return np.where(np.isfinite(out), out, np.nan)
