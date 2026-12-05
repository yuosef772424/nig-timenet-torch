"""vol_term_structure: short-window NATR over long-window NATR.

PURPOSE:  Column `vol_term_structure`: VOL_TERM_s_l = NATR_s / NATR_l (above 1: volatility rising); 1 when undefined.
TAGS:     column, custom feature, volatility term structure, natr ratio, past, component
PITFALLS: Plain rolling-mean true range, not the Wilder NATR of the indicator column.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class VolTermStructureParams:
    short: int = 3
    long: int = 30


def _outputs(p: VolTermStructureParams) -> tuple[str, ...]:
    return (f"VOL_TERM_{p.short}_{p.long}",)


@COLUMNS.register("vol_term_structure", params=VolTermStructureParams,
                  description="short-window NATR over long-window NATR",
                  outputs=_outputs, kinds=lambda p: ("ratio",),
                  warmup=lambda p: p.long, look="past")
def vol_term_structure(bars: Bars, p: VolTermStructureParams) -> np.ndarray:
    return column_math.run_family(
        "vol_term_structure", bars, _outputs(p), vol_term_structure_pairs=((p.short, p.long),))
