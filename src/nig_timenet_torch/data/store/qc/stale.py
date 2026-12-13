"""stale: marks the bars of dead coins and flat zero-volume runs (exact port of the TF stale_bars_audit).

PURPOSE:  Check `stale`: the tail after the last real trade (volume > 0 and a price change) if >= min_run bars, plus
          every run of >= min_run flat zero-volume bars; min_run = max(2, ceil(hours / bar hours)), 168 h by default.
TAGS:     qc, stale bars, delisted coins, dead coins, flat bars, zero volume, last real trade, survivorship, component
PITFALLS: a bar with volume > 0 and no price change is NOT stale unless it lies in the dead tail; a short tail (live
          coin) stays unmarked; it looks at the whole coin history (a cleaning decision, never a model input); runs
          are counted on consecutive ROWS, so the build must hand over de-duplicated rows (gaps are not filled).
"""

import math
from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.store.qc import QC_CHECKS


@dataclass(frozen=True)
class StaleParams:
    min_run_hours: float = 168.0


def _ohlcv(cols: dict):
    return [np.asarray(cols[c], dtype="float64") for c in OHLCV_COLUMNS]


def flat_zero_volume(cols: dict) -> np.ndarray:
    """Bars with volume == 0 and open == high == low == close (NaN -> False)."""
    o, h, low, c, v = _ohlcv(cols)
    with np.errstate(invalid="ignore"):
        return (v == 0) & (o == h) & (h == low) & (low == c)


def real_trade_mask(cols: dict) -> np.ndarray:
    """Bars with volume > 0 and a price change (high > low, or close != previous close)."""
    _, h, low, c, v = _ohlcv(cols)
    prev = np.r_[np.nan, c[:-1]]
    with np.errstate(invalid="ignore"):
        moved = (h > low) | ((c != prev) & ~np.isnan(prev))
        return (v > 0) & moved


def _runs(mask: np.ndarray):
    """(start, length) of maximal True runs."""
    if not mask.any():
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return starts, ends - starts


def tail_start(cols: dict) -> int:
    """Row position right after the last real trade (0 if there is none; n if the last bar is real)."""
    real = np.where(real_trade_mask(cols))[0]
    return int(real[-1]) + 1 if len(real) else 0


def stale_bar_mask(cols: dict, min_run: int) -> np.ndarray:
    """True for stale bars: the tail after the last real trade (if >= min_run bars) and every run of >= min_run
    consecutive flat zero-volume bars."""
    n = len(cols["close"])
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    ts = tail_start(cols)
    if n - ts >= min_run:
        out[ts:] = True
    starts, lens = _runs(flat_zero_volume(cols))
    for s, ln in zip(starts, lens, strict=True):
        if ln >= min_run:
            out[s:s + ln] = True
    return out


def min_run_from_hours(hours: float, base_ms: int) -> int:
    """ceil(hours / bar hours), never below 2 (the TF rule)."""
    if not (math.isfinite(hours) and hours > 0):
        raise ValueError(f"min_run_hours must be a finite number > 0, got {hours!r}")
    return max(2, int(math.ceil(hours / (base_ms / 3_600_000.0) - 1e-9)))


@QC_CHECKS.register("stale", params=StaleParams,
                    description="dead tail after the last real trade and flat zero-volume runs of >= min_run_hours")
def stale(cols: dict, p: StaleParams, base_ms: int) -> np.ndarray:
    return stale_bar_mask(cols, min_run_from_hours(float(p.min_run_hours), base_ms))
