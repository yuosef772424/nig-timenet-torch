"""market_beta: rolling beta of the coin's 1-bar return on the reference's.

PURPOSE:  Column `market_beta`: MKT_BETA_w = rolling cov / var over w bars of the coin's pct return against the
          aligned reference return; 0 where undefined.
TAGS:     column, cross asset, panel, market, beta, reference coin, past, component
PITFALLS: the reference coin must be in the store (else every value is 0); the reference itself gets 0; the reference
          series is aligned to a coin's own bar times by forward fill, so a coin at time t sees the
          reference bar at or before t.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MarketBetaParams:
    reference: str = "BTCUSDT"
    window: int = 20


def _outputs(p: MarketBetaParams) -> tuple[str, ...]:
    return (f"MKT_BETA_{p.window}",)


@COLUMNS.register("market_beta", params=MarketBetaParams,
                  description="rolling beta of the coin's 1-bar return on the reference's",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: p.window, look="past", scope="panel")
def market_beta(panel: dict[str, Bars], p: MarketBetaParams) -> dict[str, np.ndarray]:
    return column_math.run_market(panel, p.reference, {"corr_windows": [], "beta_windows": [p.window]},
                                  _outputs(p))
