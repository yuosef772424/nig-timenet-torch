"""market_crash_rebound: 1 when the reference coin fell by the threshold from its rolling high within the recent window.

PURPOSE:  Column `market_crash_rebound`: MKT_CRASH_REBOUND_REGIME (0/1) of the reference coin's close, aligned to each
          coin's bars.
TAGS:     column, cross asset, panel, market, crash, rebound, regime, reference coin, past, component
PITFALLS: the reference coin must be in the store (else every value is 0); the reference itself gets 0; the reference
          series is aligned to a coin's own bar times by forward fill, so a coin at time t sees the
          reference bar at or before t.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MarketCrashReboundParams:
    reference: str = "BTCUSDT"
    high_lookback: int = 60
    recent_window: int = 30
    drawdown_threshold: float = -0.3


def _outputs(p: MarketCrashReboundParams) -> tuple[str, ...]:
    return ("MKT_CRASH_REBOUND_REGIME",)


@COLUMNS.register("market_crash_rebound", params=MarketCrashReboundParams,
                  description="1 when the reference coin fell by the threshold from its rolling high recently",
                  outputs=_outputs, kinds=lambda p: ("flag",),
                  warmup=lambda p: max(2, p.high_lookback // 2), look="past", scope="panel")
def market_crash_rebound(panel: dict[str, Bars], p: MarketCrashReboundParams) -> dict[str, np.ndarray]:
    return column_math.run_market(
        panel, p.reference,
        {"corr_windows": [], "beta_windows": [], "crash_rebound_regime": dict(
            high_lookback=p.high_lookback, recent_window=p.recent_window, drawdown_threshold=p.drawdown_threshold)},
        _outputs(p))
