"""time_features: sine / cosine of the hour of day and the day of week of the bar open time.

PURPOSE:  Column `time_features`: TIME_hour_sin, TIME_hour_cos (param hour) and TIME_dow_sin, TIME_dow_cos, kind time.
TAGS:     column, custom feature, calendar, time, hour of day, day of week, cyclic, past, component
PITFALLS: UTC open time of the bar; the hour pair is constant on a daily frame (set hour=False there); never scaled
          (kind time); known at the bar's open, so it carries no future information.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store import column_math
from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class TimeFeaturesParams:
    hour: bool = True


def _outputs(p: TimeFeaturesParams) -> tuple[str, ...]:
    return ("TIME_hour_sin", "TIME_hour_cos")[: 2 * int(p.hour)] + ("TIME_dow_sin", "TIME_dow_cos")


@COLUMNS.register("time_features", params=TimeFeaturesParams, description="sin/cos of hour of day and day of week",
                  outputs=_outputs, kinds=lambda p: ("time",) * len(_outputs(p)), warmup=lambda p: 0, look="past")
def time_features(bars: Bars, p: TimeFeaturesParams) -> np.ndarray:
    return column_math.time_features(bars.ts, p.hour)
