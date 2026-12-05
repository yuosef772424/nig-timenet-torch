"""synthetic: a seeded random-walk coin for tests and demos, in the store's dict-of-arrays contract.

PURPOSE:  Source `synthetic`: calls `data.sources.synthetic_market` for one coin (base bars of `freq`, default 15m)
          and converts the frame to ts int64 ms + float64 OHLCV arrays. Deterministic: the same (days, seed, name)
          gives the same bars.
TAGS:     source, synthetic, random walk, test data, demo, SOURCES registry, component
PITFALLS: the walk's seed is `seed + crc32(name) % 100000`, so every coin differs and the result does not depend on
          which other coins are built (the old generator used the coin's list position); no stagger of the start.
"""

import zlib
from dataclasses import dataclass

import pandas as pd

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.sources import synthetic_market
from nig_timenet_torch.data.store.sources import SOURCES

_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


@dataclass(frozen=True)
class SyntheticParams:
    days: int = 30
    seed: int = 0
    freq: str = "15m"


@SOURCES.register("synthetic", params=SyntheticParams,
                  description="seeded random-walk bars of one coin (tests and demos), base frame freq")
def synthetic(p: SyntheticParams, name: str) -> dict:
    seed = p.seed + zlib.crc32(name.encode()) % 100000
    df = synthetic_market([name], p.days, seed, p.freq)[name]
    out = {"ts": ((df.index - _EPOCH) // pd.Timedelta(milliseconds=1)).to_numpy(dtype="int64")}
    for c in OHLCV_COLUMNS:
        out[c] = df[c].to_numpy(dtype="float64")
    return out
