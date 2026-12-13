"""returns: log return over h bars, in percent.

PURPOSE:  Column `returns`: RET_h = 100 * (log close_t - log close_{t-h}); param h.
TAGS:     column, custom feature, returns, log return, percent, past, component
PITFALLS: NaN for the first h bars; a percent value (x100), the old RET_ family.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class ReturnsParams:
    h: int = 1


def _outputs(p: ReturnsParams) -> tuple[str, ...]:
    return (f"RET_{p.h}",)


@COLUMNS.register("returns", params=ReturnsParams,
                  description="log return over h bars, in percent",
                  outputs=_outputs, kinds=lambda p: ("log_return",),
                  warmup=lambda p: p.h, look="past")
def returns(bars: Bars, p: ReturnsParams) -> np.ndarray:
    return column_math.run_family(
        "returns", bars, _outputs(p), returns=(p.h,))
