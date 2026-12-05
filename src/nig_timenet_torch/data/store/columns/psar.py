"""psar: parabolic SAR direction (+1 long, -1 short).

PURPOSE:  Column `psar`: PSAR_DIR from pandas_ta_classic psar (af0 0.02, af 0.02, max 0.2).
TAGS:     column, custom feature, psar, parabolic sar, direction, past, component
PITFALLS: 0 where neither side is defined (the first bar).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class PsarParams:
    pass


def _outputs(p: PsarParams) -> tuple[str, ...]:
    return ("PSAR_DIR",)


@COLUMNS.register("psar", params=PsarParams,
                  description="parabolic SAR direction (+1 long, -1 short)",
                  outputs=_outputs, kinds=lambda p: ("flag",),
                  warmup=lambda p: 1, look="past")
def psar(bars: Bars, p: PsarParams) -> np.ndarray:
    return column_math.run_family(
        "psar", bars, _outputs(p), psar_enabled=True)
