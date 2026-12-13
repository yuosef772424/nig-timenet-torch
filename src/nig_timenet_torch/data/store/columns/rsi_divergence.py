"""rsi_divergence: price momentum z-score minus RSI-14 momentum z-score.

PURPOSE:  Column `rsi_divergence`: RSI_DIVERGENCE_l = z(price change over l) - z(RSI-14 change over l), z over max(4l,
          20) bars.
TAGS:     column, custom feature, rsi divergence, momentum divergence, z-score, past, component
PITFALLS: Computes RSI 14 itself; 0 where undefined; warm-up is 14 + max(4l, 20) + l.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class RsiDivergenceParams:
    length: int = 14


def _outputs(p: RsiDivergenceParams) -> tuple[str, ...]:
    return (f"RSI_DIVERGENCE_{p.length}",)


@COLUMNS.register("rsi_divergence", params=RsiDivergenceParams,
                  description="price momentum z-score minus RSI-14 momentum z-score",
                  outputs=_outputs, kinds=lambda p: ("osc_signed",),
                  warmup=lambda p: 14 + max(4 * p.length, 20) + p.length, look="past")
def rsi_divergence(bars: Bars, p: RsiDivergenceParams) -> np.ndarray:
    return column_math.run_family(
        "rsi_divergence", bars, _outputs(p), rsi_divergence_windows=(p.length,))
