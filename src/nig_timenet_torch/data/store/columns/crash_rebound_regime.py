"""crash_rebound_regime: 1 when the close fell by the threshold from its rolling high within the recent window.

PURPOSE:  Column `crash_rebound_regime`: CRASH_REBOUND_REGIME (0/1) from drawdown vs a rolling high.
TAGS:     column, custom feature, crash, rebound, regime, drawdown, past, component
PITFALLS: Needs high_lookback // 2 bars for the first rolling high.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class CrashReboundRegimeParams:
    high_lookback: int = 60
    recent_window: int = 30
    drawdown_threshold: float = -0.3


def _outputs(p: CrashReboundRegimeParams) -> tuple[str, ...]:
    return ("CRASH_REBOUND_REGIME",)


@COLUMNS.register("crash_rebound_regime", params=CrashReboundRegimeParams,
                  description="1 when the close fell by the threshold from its rolling high within the recent window",
                  outputs=_outputs, kinds=lambda p: ("flag",),
                  warmup=lambda p: max(2, p.high_lookback // 2), look="past")
def crash_rebound_regime(bars: Bars, p: CrashReboundRegimeParams) -> np.ndarray:
    return column_math.run_family(
        "crash_rebound", bars, _outputs(p), crash_rebound_regime=dict(high_lookback=p.high_lookback,
        recent_window=p.recent_window, drawdown_threshold=p.drawdown_threshold))
