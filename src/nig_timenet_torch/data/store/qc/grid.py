"""grid: marks bars that are off the base-frame grid or follow a missing bar.

PURPOSE:  Checks `off_grid` (ts % base_ms != 0) and `after_gap` (the previous row is not exactly ts - base_ms; the
          first row is False). Both return a bool mask of the coin's length.
TAGS:     qc, grid, gaps, off grid, missing bars, timestamps, component
PITFALLS: `after_gap` marks the bar AFTER the hole, not the hole (there is no row for it); it assumes sorted,
          de-duplicated ts (the build guarantees it); a row after an off-grid row is also an after_gap.
"""

from dataclasses import dataclass

import numpy as np

from nig_timenet_torch.data.store.qc import QC_CHECKS


@dataclass(frozen=True)
class OffGridParams:
    pass


@dataclass(frozen=True)
class AfterGapParams:
    pass


@QC_CHECKS.register("off_grid", params=OffGridParams, description="bar open time not a multiple of the base frame")
def off_grid(cols: dict, p: OffGridParams, base_ms: int) -> np.ndarray:
    return np.asarray(cols["ts"], dtype="int64") % int(base_ms) != 0


@QC_CHECKS.register("after_gap", params=AfterGapParams,
                    description="the previous row is not exactly one base bar earlier (first row False)")
def after_gap(cols: dict, p: AfterGapParams, base_ms: int) -> np.ndarray:
    ts = np.asarray(cols["ts"], dtype="int64")
    out = np.zeros(len(ts), dtype=bool)
    if len(ts) > 1:
        out[1:] = np.diff(ts) != int(base_ms)
    return out
