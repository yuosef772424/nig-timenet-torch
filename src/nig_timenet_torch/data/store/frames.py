"""frames: the frame converter, base bars -> a larger frame by numpy reduceat.

PURPOSE:  `frame_ms(frame)` and `resample(cols, base_ms, frame)`: open first, high max, low min, close last, volume
          and other sums over UTC-epoch buckets (`ts // step_ms`); output ts = bucket start; only FULL buckets survive.
TAGS:     frame converter, resample, larger frames, 1h, 4h, 1D, reduceat, full buckets, epoch buckets, raw store
PITFALLS: a bucket with a missing, duplicate or off-grid bar is dropped (off-grid rows are ignored first); the frame
          must divide one day or be a whole number of days, else ValueError; a frame equal to the base returns the
          input unchanged; a finer or non-multiple frame raises; ts must be sorted and unique (the store's are).
"""

import numpy as np
import pandas as pd

from nig_timenet_torch.data.sources import normalize_tf

__all__ = ["frame_ms", "full_buckets", "resample"]

_DAY_MS = 86_400_000
_SUM = ("volume", "quote_volume", "trades", "taker_buy_volume", "taker_buy_quote_volume")


def frame_ms(frame: str) -> int:
    """Length of a fixed-length frame string ('15m', '1h', '4h', '1D') in ms."""
    try:
        ms = int(pd.Timedelta(normalize_tf(frame)) // pd.Timedelta(milliseconds=1))
    except (ValueError, TypeError) as e:
        raise ValueError(f"frame {frame!r} is not a fixed-length offset") from e
    if ms <= 0:
        raise ValueError(f"frame {frame!r} has no positive length")
    return ms


def full_buckets(ts: np.ndarray, base_ms: int, frame: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """(on, starts, full, step): `on` = on-grid rows; over ts[on], `starts` = first row of every epoch bucket and
    `full` = buckets holding all step/base bars. The one bucket rule of `resample` and of frame QC masks."""
    step = frame_ms(frame)
    base_ms = int(base_ms)
    if step < base_ms:
        raise ValueError(f"frame {frame!r} is finer than the base ({base_ms} ms): bars cannot be split")
    if step % base_ms:
        raise ValueError(f"frame {frame!r} is not a whole multiple of the base ({base_ms} ms)")
    if step % _DAY_MS and _DAY_MS % step:
        raise ValueError(f"frame {frame!r} must divide one day or be a whole number of days")
    ts = np.asarray(ts, dtype="int64")
    on = ts % base_ms == 0
    t = ts[on]
    if len(t) == 0:
        return on, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=bool), step
    bucket = t // step
    starts = np.r_[0, np.flatnonzero(np.diff(bucket)) + 1]
    counts = np.diff(np.r_[starts, len(t)])
    # a full count of unique on-grid bars in one bucket == every slot present (ts sorted and unique)
    return on, starts, counts == step // base_ms, step


def resample(cols: dict, base_ms: int, frame: str) -> dict:
    """Base bars (dict of arrays, `ts` in ms) -> the bars of `frame`; see the module card."""
    if frame_ms(frame) == int(base_ms):
        return cols
    on, starts, full, step = full_buckets(cols["ts"], base_ms, frame)
    if not on.all():
        cols = {k: np.asarray(v)[on] for k, v in cols.items()}
    ts = np.asarray(cols["ts"], dtype="int64")
    if len(ts) == 0:
        return {k: np.asarray(v)[:0] for k, v in cols.items()}
    counts = np.diff(np.r_[starts, len(ts)])
    bucket = ts // step
    s, e = starts[full], (starts + counts - 1)[full]
    out = {"ts": bucket[s] * step}
    for k, v in cols.items():
        if k == "ts":
            continue
        v = np.asarray(v, dtype="float64")
        if k == "open":
            out[k] = v[s]
        elif k == "close":
            out[k] = v[e]
        elif k == "high":
            out[k] = np.maximum.reduceat(v, starts)[full]
        elif k == "low":
            out[k] = np.minimum.reduceat(v, starts)[full]
        elif k in _SUM:
            out[k] = np.add.reduceat(v, starts)[full]
        else:
            raise ValueError(f"resample: no aggregation rule for column {k!r}")
    return out
