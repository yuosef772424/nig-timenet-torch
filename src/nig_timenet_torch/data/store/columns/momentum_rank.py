"""momentum_rank: percentile of the coin's h-bar log return among all coins at the same time.

PURPOSE:  Column `momentum_rank`: MOM_RANK_h = cross-sectional percentile rank (0..1) of 100 * (log close - log close
          h bars ago); 0.5 where unknown.
TAGS:     column, cross asset, panel, momentum, rank, cross section, percentile, past, component
PITFALLS: ranks only the coins that have a bar at the time; changes when a coin is added to the store.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class MomentumRankParams:
    horizon: int = 24


def _outputs(p: MomentumRankParams) -> tuple[str, ...]:
    return (f"MOM_RANK_{p.horizon}",)


@COLUMNS.register("momentum_rank", params=MomentumRankParams,
                  description="percentile of the coin's h-bar log return among all coins at the same time",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: p.horizon, look="past", scope="panel")
def momentum_rank(panel: dict[str, Bars], p: MomentumRankParams) -> dict[str, np.ndarray]:
    return column_math.run_cross(panel, "rank", {"horizons": [p.horizon]}, _outputs(p))
