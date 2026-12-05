"""vol_estimators: range-based volatility estimators, Amihud illiquidity and Roll spread over w bars.

PURPOSE:  Column `vol_estimators`: PARKINSON_w, GK_w, RS_w, YZ_w, AMIHUD_w, ROLL_SPREAD_w.
TAGS:     column, custom feature, volatility estimator, parkinson, garman klass, yang zhang, amihud, past, component
PITFALLS: w >= 3 (Yang-Zhang divides by w-1); 0 where a window is undefined; Roll spread is slow (rolling apply).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class VolEstimatorsParams:
    window: int = 20


def _outputs(p: VolEstimatorsParams) -> tuple[str, ...]:
    return tuple(f"{n}_{p.window}" for n in ("PARKINSON", "GK", "RS", "YZ", "AMIHUD", "ROLL_SPREAD"))


@COLUMNS.register("vol_estimators", params=VolEstimatorsParams,
                  description="range-based volatility estimators, Amihud illiquidity and Roll spread over w bars",
                  outputs=_outputs, kinds=lambda p: ("ratio",) * 6,
                  warmup=lambda p: p.window, look="past")
def vol_estimators(bars: Bars, p: VolEstimatorsParams) -> np.ndarray:
    return column_math.run_family(
        "vol_estimators", bars, _outputs(p), vol_estimator_windows=(p.window,))
