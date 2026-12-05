"""range_rel: bar range relative to the close, in percent.

PURPOSE:  Column `range_rel`: RANGE_rel = 100 * (high - low) / close.
TAGS:     column, custom feature, range, volatility, candle, past, component
PITFALLS: Always defined (warmup 0); a percent value.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class RangeRelParams:
    pass


def _outputs(p: RangeRelParams) -> tuple[str, ...]:
    return ("RANGE_rel",)


@COLUMNS.register("range_rel", params=RangeRelParams,
                  description="bar range relative to the close, in percent",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: 0, look="past")
def range_rel(bars: Bars, p: RangeRelParams) -> np.ndarray:
    return column_math.run_family(
        "range_rel", bars, _outputs(p), candle_structure=False)
