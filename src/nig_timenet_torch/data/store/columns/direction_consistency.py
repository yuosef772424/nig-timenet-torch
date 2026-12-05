"""direction_consistency: share of the last w bars whose return has the sign of the previous bar's.

PURPOSE:  Column `direction_consistency`: DIR_CONSISTENCY_w in [0, 1]; 0.5 early.
TAGS:     column, custom feature, direction consistency, return sign, persistence, past, component
PITFALLS: A flat bar (sign 0) matches only another flat bar.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class DirectionConsistencyParams:
    window: int = 20


def _outputs(p: DirectionConsistencyParams) -> tuple[str, ...]:
    return (f"DIR_CONSISTENCY_{p.window}",)


@COLUMNS.register("direction_consistency", params=DirectionConsistencyParams,
                  description="share of the last w bars whose return has the sign of the previous bar's",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: p.window + 1, look="past")
def direction_consistency(bars: Bars, p: DirectionConsistencyParams) -> np.ndarray:
    return column_math.run_family(
        "direction_consistency", bars, _outputs(p), direction_consistency_windows=(p.window,))
