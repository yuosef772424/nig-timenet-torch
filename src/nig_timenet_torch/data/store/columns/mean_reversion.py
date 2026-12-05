"""mean_reversion: variance ratio and Hurst exponent of 1-bar returns over w bars.

PURPOSE:  Column `mean_reversion`: VR_w (variance ratio, q = max(2, w//4), 1 when undefined) and HURST_w (variance
          scaling, 0.5 when undefined).
TAGS:     column, custom feature, mean reversion, variance ratio, hurst, past, component
PITFALLS: Slow (rolling apply); defaults to 1 / 0.5 where undefined.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MeanReversionParams:
    window: int = 60


def _outputs(p: MeanReversionParams) -> tuple[str, ...]:
    return (f"VR_{p.window}", f"HURST_{p.window}")


@COLUMNS.register("mean_reversion", params=MeanReversionParams,
                  description="variance ratio and Hurst exponent of 1-bar returns over w bars",
                  outputs=_outputs, kinds=lambda p: ("ratio", "ratio"),
                  warmup=lambda p: p.window, look="past")
def mean_reversion(bars: Bars, p: MeanReversionParams) -> np.ndarray:
    return column_math.run_family(
        "mean_reversion", bars, _outputs(p), mean_reversion_windows=(p.window,))
