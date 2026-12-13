"""ath_distance: distance from the running all-time high and bars since it.

PURPOSE:  Column `ath_distance`: PCT_FROM_ATH = close / running max - 1 (<= 0) and DAYS_SINCE_ATH (bars of the frame).
TAGS:     column, custom feature, all time high, drawdown, bars since high, past, component
PITFALLS: The running max starts at the coin's first bar in the store (a longer history changes it); the name says
          days but counts bars.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class AthDistanceParams:
    pass


def _outputs(p: AthDistanceParams) -> tuple[str, ...]:
    return ("PCT_FROM_ATH", "DAYS_SINCE_ATH")


@COLUMNS.register("ath_distance", params=AthDistanceParams,
                  description="distance from the running all-time high and bars since it",
                  outputs=_outputs, kinds=lambda p: ("osc_signed", "ratio"),
                  warmup=lambda p: 0, look="past")
def ath_distance(bars: Bars, p: AthDistanceParams) -> np.ndarray:
    return column_math.run_family(
        "ath_distance", bars, _outputs(p), ath_distance_enabled=True)
