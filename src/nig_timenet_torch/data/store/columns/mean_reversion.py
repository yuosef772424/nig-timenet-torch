"""mean_reversion: variance ratio and Hurst exponent of 1-bar returns over w bars.

PURPOSE:  Column `mean_reversion`: VR_w (variance ratio, q = max(2, w//4), 1 when undefined) and HURST_w (variance
          scaling over taus 1, 2, 4, 8 below w, 0.5 when undefined); native numpy port of the old family.
TAGS:     column, custom feature, mean reversion, variance ratio, hurst, past, component
PITFALLS: defaults to 1 / 0.5 where undefined (the old fillna); the Hurst slope is the closed-form least squares slope
          (np.polyfit in the old code), equal within 1e-10; windows are exact (column_kernels), no rolling.apply.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_kernels as ck
from nig_timenet_torch.data.store.columns import COLUMNS, Bars

_TAUS = (1, 2, 4, 8)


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
    w = p.window
    ret = np.diff(np.log(np.maximum(bars["close"], ck.EPS)), prepend=np.nan)
    taus = tuple(t for t in _TAUS if t < w) or (1,)
    vr = ck.variance_ratio(ret, w, max(2, w // 4))
    hu = ck.hurst(ret, w, taus)
    return np.stack([np.where(np.isnan(vr), 1.0, vr), np.where(np.isnan(hu), 0.5, hu)], axis=1)
