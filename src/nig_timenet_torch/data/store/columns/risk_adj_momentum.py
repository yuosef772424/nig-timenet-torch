"""risk_adj_momentum: mean over std of 1-bar log returns over w bars.

PURPOSE:  Column `risk_adj_momentum`: RISK_ADJ_MOM_w; 0 when the std is 0.
TAGS:     column, custom feature, risk adjusted momentum, sharpe, return over std, past, component
PITFALLS: Per-bar (not annualised); 0 where undefined.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class RiskAdjMomentumParams:
    window: int = 20


def _outputs(p: RiskAdjMomentumParams) -> tuple[str, ...]:
    return (f"RISK_ADJ_MOM_{p.window}",)


@COLUMNS.register("risk_adj_momentum", params=RiskAdjMomentumParams,
                  description="mean over std of 1-bar log returns over w bars",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: p.window, look="past")
def risk_adj_momentum(bars: Bars, p: RiskAdjMomentumParams) -> np.ndarray:
    return column_math.run_family(
        "risk_adj_momentum", bars, _outputs(p), risk_adj_momentum_windows=(p.window,))
