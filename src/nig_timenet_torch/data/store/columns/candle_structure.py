"""candle_structure: body and wick shares of the bar range.

PURPOSE:  Column `candle_structure`: BODY_ratio, WICK_upper, WICK_lower, each divided by the bar's high-low range (0
          on a flat bar).
TAGS:     column, custom feature, candle, body, wick, structure, past, component
PITFALLS: Flat bars (high == low) give 0; wick shares are in [0, 1], the body in [-1, 1].
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class CandleStructureParams:
    pass


def _outputs(p: CandleStructureParams) -> tuple[str, ...]:
    return ("BODY_ratio", "WICK_upper", "WICK_lower")


@COLUMNS.register("candle_structure", params=CandleStructureParams,
                  description="body and wick shares of the bar range",
                  outputs=_outputs, kinds=lambda p: ("osc_signed", "ratio", "ratio"),
                  warmup=lambda p: 0, look="past")
def candle_structure(bars: Bars, p: CandleStructureParams) -> np.ndarray:
    return column_math.run_family(
        "range_rel", bars, _outputs(p), candle_structure=True)
