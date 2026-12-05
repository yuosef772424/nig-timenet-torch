"""market_return: the reference coin's return over `period` bars, aligned to each coin's bars.

PURPOSE:  Column `market_return`: MKT_ret_p = reference close.pct_change(p) forward-filled onto the coin's bar times;
          0 for the reference and where unknown.
TAGS:     column, cross asset, panel, market, reference coin, btc, return, past, component
PITFALLS: the reference coin must be in the store (else every value is 0); the reference itself gets 0; the reference
          series is aligned to a coin's own bar times by forward fill, so a coin at time t sees the
          reference bar at or before t.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MarketReturnParams:
    reference: str = "BTCUSDT"
    period: int = 1


def _outputs(p: MarketReturnParams) -> tuple[str, ...]:
    return (f"MKT_ret_{p.period}",)


@COLUMNS.register("market_return", params=MarketReturnParams,
                  description="the reference coin's return over `period` bars, aligned to each coin's bars",
                  outputs=_outputs, kinds=lambda p: ("log_return",),
                  warmup=lambda p: p.period, look="past", scope="panel")
def market_return(panel: dict[str, Bars], p: MarketReturnParams) -> dict[str, np.ndarray]:
    market = {"return_periods": [p.period], "corr_windows": [], "beta_windows": []}
    return column_math.run_market(panel, p.reference, market, _outputs(p))
