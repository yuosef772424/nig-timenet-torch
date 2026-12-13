"""excursion_ratio: the share of the upward excursion in the total excursion.

PURPOSE:  Target column `excursion_ratio` = up / (up + |down|) from the `excursions` column of the same horizon:
          near 1 the window went up, near 0 down, 0.5 symmetric.
TAGS:     target, excursion ratio, range position, horizon, look future, column, P4
PITFALLS: look="future"; depends on `excursions` through Bars.col; NaN where up + |down| is not positive (no
          movement at all, or an `up` below zero that outweighs `down`); outside [0, 1] when `up` or `down` has the
          wrong sign (the window stayed on one side of the entry close).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class ExcursionRatioParams:
    horizon: int


@COLUMNS.register("excursion_ratio", params=ExcursionRatioParams, description="up / (up + |down|) of the excursions",
                  outputs=lambda p: ("excursion_ratio",), kinds=lambda p: ("target",), warmup=lambda p: 0,
                  look="future", horizon=lambda p: p.horizon)
def excursion_ratio(bars: Bars, p: ExcursionRatioParams) -> np.ndarray:
    ex = bars.col({"name": "excursions", "params": {"horizon": p.horizon}})
    up, total = ex[:, 0], ex[:, 0] + np.abs(ex[:, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(total > 0, up / total, np.nan)
