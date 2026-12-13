"""market_correlation: rolling correlation of the coin's 1-bar return with the reference's.

PURPOSE:  Column `market_correlation`: MKT_CORR_w = rolling correlation over w bars of the coin's pct return and
          the aligned reference return; 0 where undefined.
TAGS:     column, cross asset, panel, market, correlation, reference coin, past, component
PITFALLS: the reference coin must be in the store (else every value is 0); the reference itself gets 0; the reference
          series is aligned to a coin's own bar times by forward fill, so a coin at time t sees the
          reference bar at or before t.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MarketCorrelationParams:
    reference: str = "BTCUSDT"
    window: int = 20


def _outputs(p: MarketCorrelationParams) -> tuple[str, ...]:
    return (f"MKT_CORR_{p.window}",)


@COLUMNS.register("market_correlation", params=MarketCorrelationParams,
                  description="rolling correlation of the coin's 1-bar return with the reference's",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: p.window, look="past", scope="panel")
def market_correlation(panel: dict[str, Bars], p: MarketCorrelationParams) -> dict[str, np.ndarray]:
    return column_math.run_market(panel, p.reference, {"corr_windows": [p.window], "beta_windows": []},
                                  _outputs(p))
