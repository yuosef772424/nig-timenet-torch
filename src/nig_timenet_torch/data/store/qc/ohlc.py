"""ohlc: marks bars whose prices or volume are impossible.

PURPOSE:  Checks `bad_ohlc` (low > min(open, close), high < max(open, close), any price <= 0 or NaN) and
          `bad_volume` (volume < 0 or NaN). Both return a bool mask of the coin's length.
TAGS:     qc, ohlc consistency, bad prices, negative volume, nan, data quality, component
PITFALLS: they only mark (the bar stays in the store); a NaN volume is bad, a zero volume is not (zero volume is the
          `stale` check's business); the two checks have separate params classes with no fields.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.store.qc import QC_CHECKS


@dataclass(frozen=True)
class BadOhlcParams:
    pass


@dataclass(frozen=True)
class BadVolumeParams:
    pass


@QC_CHECKS.register("bad_ohlc", params=BadOhlcParams,
                    description="low above min(open, close), high below max(open, close), or a price <= 0 or NaN")
def bad_ohlc(cols: dict, p: BadOhlcParams, base_ms: int) -> np.ndarray:
    o, h, low, c = (np.asarray(cols[k], dtype="float64") for k in OHLCV_COLUMNS[:4])
    with np.errstate(invalid="ignore"):
        ok = (low <= np.minimum(o, c)) & (h >= np.maximum(o, c)) & (low > 0) & (o > 0) & (h > 0) & (c > 0)
    return ~ok   # NaN makes every comparison False -> bad


@QC_CHECKS.register("bad_volume", params=BadVolumeParams, description="volume below zero or NaN")
def bad_volume(cols: dict, p: BadVolumeParams, base_ms: int) -> np.ndarray:
    v = np.asarray(cols["volume"], dtype="float64")
    with np.errstate(invalid="ignore"):
        return ~(v >= 0)
