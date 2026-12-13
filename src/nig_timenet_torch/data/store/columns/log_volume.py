"""log_volume: log(1 + volume) of the bar.

PURPOSE:  Column `log_volume`: one output `v` = log1p(volume), kind volume, warmup 0.
TAGS:     column, volume, log1p, heavy tail, past, component
PITFALLS: a negative volume (log1p of <= -1) or a NaN volume gives NaN; it is a level, not a change: the normaliser of
          kind `volume` decides how it is scaled.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store.columns import COLUMNS, Bars


@dataclass(frozen=True)
class LogVolumeParams:
    pass


@COLUMNS.register("log_volume", params=LogVolumeParams, description="log1p(volume)",
                  outputs=lambda p: ("v",), kinds=lambda p: ("volume",), warmup=lambda p: 0, look="past")
def log_volume(bars: Bars, p: LogVolumeParams) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.log1p(bars["volume"])
    out[~np.isfinite(out)] = np.nan
    return out
