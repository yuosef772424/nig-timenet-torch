"""jump: share of the realised variance that is jumps over w bars.

PURPOSE:  Column `jump`: JUMP_RATIO_w = max(RV - BV, 0) / RV in [0, 1] (realised vs bipower variation).
TAGS:     column, custom feature, jump, bipower variation, realised variance, past, component
PITFALLS: 0 where RV is 0; slow (rolling apply).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class JumpParams:
    window: int = 20


def _outputs(p: JumpParams) -> tuple[str, ...]:
    return (f"JUMP_RATIO_{p.window}",)


@COLUMNS.register("jump", params=JumpParams,
                  description="share of the realised variance that is jumps over w bars",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: p.window, look="past")
def jump(bars: Bars, p: JumpParams) -> np.ndarray:
    return column_math.run_family(
        "jump", bars, _outputs(p), jump_windows=(p.window,))
