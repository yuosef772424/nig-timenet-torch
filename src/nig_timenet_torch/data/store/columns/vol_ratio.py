"""vol_ratio: log of the short-window over the long-window standard deviation of 1-bar returns.

PURPOSE:  Column `vol_ratio`: VOLR_s_l = log(std_s / std_l) of 1-bar log returns; 0 when undefined.
TAGS:     column, custom feature, volatility ratio, std ratio, log ratio, past, component
PITFALLS: 0 where the long std is 0; needs long bars of returns (one more than the bars).
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class VolRatioParams:
    short: int = 5
    long: int = 20


def _outputs(p: VolRatioParams) -> tuple[str, ...]:
    return (f"VOLR_{p.short}_{p.long}",)


@COLUMNS.register("vol_ratio", params=VolRatioParams,
                  description="log of the short-window over the long-window standard deviation of 1-bar returns",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: p.long, look="past")
def vol_ratio(bars: Bars, p: VolRatioParams) -> np.ndarray:
    return column_math.run_family(
        "vol_ratio", bars, _outputs(p), vol_windows=((p.short, p.long),))
