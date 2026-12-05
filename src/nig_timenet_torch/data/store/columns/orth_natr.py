"""orth_natr: multi-horizon momentum made rank-orthogonal to NATR at each time.

PURPOSE:  Column `orth_natr`: MOM_ORTH_NATR = rank residual of the z-scored mean of the horizons' momentum on NATR
          across the coins at each time, in about [-1, 1].
TAGS:     column, cross asset, panel, momentum, orthogonal, natr, residual, cross section, past, component
PITFALLS: needs min_assets coins with values at a time (else 0); changes when a coin is added; the z-score uses a
          rolling norm_window of |momentum|.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class OrthNatrParams:
    horizons: tuple[int, ...] = (1, 3, 6, 12, 24)
    natr_length: int = 14
    min_assets: int = 5
    norm_window: int = 32
    clip: float = 5.0
    eps: float = 1e-8


def _outputs(p: OrthNatrParams) -> tuple[str, ...]:
    return ("MOM_ORTH_NATR",)


@COLUMNS.register("orth_natr", params=OrthNatrParams,
                  description="multi-horizon momentum made rank-orthogonal to NATR at each time",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: max(p.horizons) + p.norm_window + p.natr_length, look="past", scope="panel")
def orth_natr(panel: dict[str, Bars], p: OrthNatrParams) -> dict[str, np.ndarray]:
    return column_math.run_cross(
        panel, "orth",
        {"orth": {"horizons": list(p.horizons), "natr_length": p.natr_length, "min_assets": p.min_assets},
         "norm_window": p.norm_window, "clip": p.clip, "eps": p.eps}, _outputs(p))
