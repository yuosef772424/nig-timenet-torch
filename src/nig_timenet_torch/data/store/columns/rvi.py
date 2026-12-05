"""rvi: relative volatility index (pandas_ta_classic) of length w.

PURPOSE:  Column `rvi`: RVI_w from pandas_ta_classic `rvi`, 0..100.
TAGS:     column, custom feature, rvi, relative volatility index, oscillator, past, component
PITFALLS: NaN until the indicator has enough bars; the library's own definition.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class RviParams:
    window: int = 14


def _outputs(p: RviParams) -> tuple[str, ...]:
    return (f"RVI_{p.window}",)


@COLUMNS.register("rvi", params=RviParams,
                  description="relative volatility index (pandas_ta_classic) of length w",
                  outputs=_outputs, kinds=lambda p: ("osc_0_100",),
                  warmup=lambda p: 2 * p.window, look="past")
def rvi(bars: Bars, p: RviParams) -> np.ndarray:
    return column_math.run_family(
        "rvi", bars, _outputs(p), rvi_windows=(p.window,))
