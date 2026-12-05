"""volume_z: z-score of log1p(volume) over the last w bars.

PURPOSE:  Column `volume_z`: VOLZ_w = (log1p(volume) - mean_w) / std_w; 0 when the std is 0.
TAGS:     column, custom feature, volume, z-score, log volume, past, component
PITFALLS: 0 on a constant window; NaN before w-1 bars.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class VolumeZParams:
    window: int = 20


def _outputs(p: VolumeZParams) -> tuple[str, ...]:
    return (f"VOLZ_{p.window}",)


@COLUMNS.register("volume_z", params=VolumeZParams,
                  description="z-score of log1p(volume) over the last w bars",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: p.window - 1, look="past")
def volume_z(bars: Bars, p: VolumeZParams) -> np.ndarray:
    return column_math.run_family(
        "volume_z", bars, _outputs(p), volume_window=p.window)
