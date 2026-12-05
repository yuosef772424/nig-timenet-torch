"""dominant_excursion: which side of the entry the price moved further, and by how much.

PURPOSE:  Target column with outputs `direction` (+1 when |up| > |down|, -1 when |down| > |up|, 0 on a tie) and
          `magnitude` = max(|up|, |down|), from the `excursions` column of the same horizon.
TAGS:     target, dominant excursion, direction, magnitude, horizon, look future, column, P4
PITFALLS: look="future"; depends on `excursions` through Bars.col (the engine records it in the fingerprint); the
          direction is the side of the LARGER absolute excursion, not the sign of the close return; NaN where the
          excursions are NaN (direction too).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store.columns import COLUMNS, Bars

OUTPUTS = ("direction", "magnitude")


@dataclass(frozen=True)
class DominantExcursionParams:
    horizon: int


@COLUMNS.register("dominant_excursion", params=DominantExcursionParams,
                  description="side (+1 / -1 / 0) and size of the larger of the up and down excursions",
                  outputs=lambda p: OUTPUTS, kinds=lambda p: ("target",) * len(OUTPUTS), warmup=lambda p: 0,
                  look="future", horizon=lambda p: p.horizon)
def dominant_excursion(bars: Bars, p: DominantExcursionParams) -> np.ndarray:
    ex = bars.col({"name": "excursions", "params": {"horizon": p.horizon}})
    up, down = np.abs(ex[:, 0]), np.abs(ex[:, 1])
    direction = np.where(np.isnan(up) | np.isnan(down), np.nan, np.sign(up - down))
    return np.stack([direction, np.fmax(up, down)], axis=1)
