"""market_lag_return: the reference coin's 1-bar return `lag` bars ago.

PURPOSE:  Column `market_lag_return`: MKT_LAG_RET_k = reference 1-bar return shifted by k bars, aligned to each coin's
          bars.
TAGS:     column, cross asset, panel, market, reference coin, lag, return, past, component
PITFALLS: the reference coin must be in the store (else every value is 0); the reference itself gets 0; the reference
          series is aligned to a coin's own bar times by forward fill, so a coin at time t sees the
          reference bar at or before t.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MarketLagReturnParams:
    reference: str = "BTCUSDT"
    lag: int = 1


def _outputs(p: MarketLagReturnParams) -> tuple[str, ...]:
    return (f"MKT_LAG_RET_{p.lag}",)


@COLUMNS.register("market_lag_return", params=MarketLagReturnParams,
                  description="the reference coin's 1-bar return `lag` bars ago",
                  outputs=_outputs, kinds=lambda p: ("log_return",),
                  warmup=lambda p: p.lag + 1, look="past", scope="panel")
def market_lag_return(panel: dict[str, Bars], p: MarketLagReturnParams) -> dict[str, np.ndarray]:
    return column_math.run_market(panel, p.reference, {"lag_windows": [p.lag], "corr_windows": [], "beta_windows": []},
                                  _outputs(p))
