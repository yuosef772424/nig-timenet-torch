"""supertrend: supertrend direction and the close's stretch from its line.

PURPOSE:  Column `supertrend`: SUPERT_DIR_w (+1/-1, 0 early) and SUPERT_STRETCH_w = 100 * (close - line) / close;
          multiplier 3.
TAGS:     column, custom feature, supertrend, trend direction, stretch, past, component
PITFALLS: 0 until the indicator has bars; the stretch is signed percent.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class SupertrendParams:
    window: int = 10


def _outputs(p: SupertrendParams) -> tuple[str, ...]:
    return (f"SUPERT_DIR_{p.window}", f"SUPERT_STRETCH_{p.window}")


@COLUMNS.register("supertrend", params=SupertrendParams,
                  description="supertrend direction and the close's stretch from its line",
                  outputs=_outputs, kinds=lambda p: ("flag", "osc_signed"),
                  warmup=lambda p: p.window, look="past")
def supertrend(bars: Bars, p: SupertrendParams) -> np.ndarray:
    return column_math.run_family(
        "supertrend", bars, _outputs(p), supertrend_windows=(p.window,))
