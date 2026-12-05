"""vol_asymmetry: down-variance minus up-variance over their sum, w bars.

PURPOSE:  Column `vol_asymmetry`: VOL_ASYMMETRY_w in [-1, 1].
TAGS:     column, custom feature, volatility asymmetry, downside variance, semivariance, past, component
PITFALLS: 0 where both are 0.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class VolAsymmetryParams:
    window: int = 20


def _outputs(p: VolAsymmetryParams) -> tuple[str, ...]:
    return (f"VOL_ASYMMETRY_{p.window}",)


@COLUMNS.register("vol_asymmetry", params=VolAsymmetryParams,
                  description="down-variance minus up-variance over their sum, w bars",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: p.window, look="past")
def vol_asymmetry(bars: Bars, p: VolAsymmetryParams) -> np.ndarray:
    return column_math.run_family(
        "vol_asymmetry", bars, _outputs(p), vol_asymmetry_windows=(p.window,))
