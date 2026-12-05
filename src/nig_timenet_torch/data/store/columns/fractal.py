"""fractal: Williams fractal flags of a centred window, shifted by half a window so they are causal.

PURPOSE:  Column `fractal`: FRACTAL_high_w and FRACTAL_low_w (0/1): the bar w//2 bars ago was the extreme of a w-bar
          centred window.
TAGS:     column, custom feature, fractal, williams, extremes, swing, past, component
PITFALLS: The flag is known w//2 bars late by construction (causal); 0 early on.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class FractalParams:
    window: int = 5


def _outputs(p: FractalParams) -> tuple[str, ...]:
    return (f"FRACTAL_high_{p.window}", f"FRACTAL_low_{p.window}")


@COLUMNS.register("fractal", params=FractalParams,
                  description="Williams fractal flags of a centred window, shifted by half a window so they are causal",
                  outputs=_outputs, kinds=lambda p: ("flag", "flag"),
                  warmup=lambda p: p.window, look="past")
def fractal(bars: Bars, p: FractalParams) -> np.ndarray:
    return column_math.run_family(
        "fractal", bars, _outputs(p), fractal_windows=(p.window,))
