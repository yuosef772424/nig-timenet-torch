"""jump: share of the realised variance that is jumps over w bars.

PURPOSE:  Column `jump`: JUMP_RATIO_w = max(RV - BV, 0) / RV in [0, 1] (realised vs bipower variation).
TAGS:     column, custom feature, jump, bipower variation, realised variance, past, component
PITFALLS: 0 where RV is 0 (the old fillna); native numpy port (column_kernels.jump_ratio), no rolling.apply.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_kernels as ck
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class JumpParams:
    window: int = 20


def _outputs(p: JumpParams) -> tuple[str, ...]:
    return (f"JUMP_RATIO_{p.window}",)


@COLUMNS.register("jump", params=JumpParams,
                  description="share of the realised variance that is jumps over w bars",
                  outputs=_outputs, kinds=lambda p: ("unit",),
                  warmup=lambda p: p.window, look="past")
def jump(bars: Bars, p: JumpParams) -> np.ndarray:
    ret = np.diff(np.log(np.maximum(bars["close"], ck.EPS)), prepend=np.nan)
    out = ck.jump_ratio(ret, p.window)
    return np.where(np.isnan(out), 0.0, out)
