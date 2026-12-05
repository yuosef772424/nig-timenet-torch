"""breadth: the share of the coins whose h-bar return is positive at each time.

PURPOSE:  Column `breadth`: MKT_BREADTH_h = mean over the coins of (sum of h 1-bar returns > 0) at the same bar time,
          forward-filled onto the coin's bars; 0.5 where unknown.
TAGS:     column, cross asset, panel, breadth, advancing share, universe, past, component
PITFALLS: uses the coins that have a bar at the time (a coin with no bar there counts as missing); a value in [0, 1];
          the share needs every coin of the store, so it changes when a coin is added.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class BreadthParams:
    horizon: int = 24


def _outputs(p: BreadthParams) -> tuple[str, ...]:
    return (f"MKT_BREADTH_{p.horizon}",)


@COLUMNS.register("breadth", params=BreadthParams,
                  description="the share of the coins whose h-bar return is positive at each time",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: p.horizon, look="past", scope="panel")
def breadth(panel: dict[str, Bars], p: BreadthParams) -> dict[str, np.ndarray]:
    return column_math.run_cross(panel, "breadth", {"horizons": [p.horizon]}, _outputs(p))
