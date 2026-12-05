"""position_in_range: where the close sits inside the w-bar high/low range.

PURPOSE:  Column `position_in_range`: POS_w = (close - lowest low) / (highest high - lowest low) over w bars; 0.5 on a
          flat range.
TAGS:     column, custom feature, position in range, stochastic, range, past, component
PITFALLS: A value in [0, 1]; 0.5 when the range is flat; NaN before w-1 bars.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class PositionInRangeParams:
    window: int = 50


def _outputs(p: PositionInRangeParams) -> tuple[str, ...]:
    return (f"POS_{p.window}",)


@COLUMNS.register("position_in_range", params=PositionInRangeParams,
                  description="where the close sits inside the w-bar high/low range",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: p.window - 1, look="past")
def position_in_range(bars: Bars, p: PositionInRangeParams) -> np.ndarray:
    return column_math.run_family(
        "position_in_range", bars, _outputs(p), range_windows=(p.window,))
