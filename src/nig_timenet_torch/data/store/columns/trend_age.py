"""trend_age: bars since the last fractal high and low.

PURPOSE:  Column `trend_age`: BARS_SINCE_HIGH_w and BARS_SINCE_LOW_w, capped at 10 w (w before the first fractal).
TAGS:     column, custom feature, trend age, bars since, fractal, past, component
PITFALLS: Counts bars of the frame; capped; known with the fractal's half-window delay.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class TrendAgeParams:
    window: int = 5


def _outputs(p: TrendAgeParams) -> tuple[str, ...]:
    return (f"BARS_SINCE_HIGH_{p.window}", f"BARS_SINCE_LOW_{p.window}")


@COLUMNS.register("trend_age", params=TrendAgeParams,
                  description="bars since the last fractal high and low",
                  outputs=_outputs, kinds=lambda p: ("ratio", "ratio"),
                  warmup=lambda p: p.window, look="past")
def trend_age(bars: Bars, p: TrendAgeParams) -> np.ndarray:
    return column_math.run_family(
        "trend_age", bars, _outputs(p), trend_age_windows=(p.window,))
