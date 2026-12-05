"""Column components of the store: anything computed per bar (features, per-bar normalised channels, filters, targets).

PURPOSE:  The COLUMNS registry, the kinds vocabulary and `Bars`, the read-only view of one coin in one frame that a
          column function receives. Contract: docs/plans/2026-12-05-p3-p6-spec.md ("COLUMNS").
TAGS:     column, COLUMNS registry, Bars, kinds, warmup, look, past, future, target, feature, component
PITFALLS: declarations `outputs`, `kinds`, `warmup` (and `horizon` when look="future") are FUNCTIONS of the params;
          every kind must be in KINDS; a look="past" column may use bars <= t only (the leakage check of P1 holds it to
          that); `Bars.col` is how a column depends on another one (the engine records the input fingerprint).
"""

from collections.abc import Callable, Mapping

import numpy as np

from nig_timenet_torch.core.components import ComponentRegistry

__all__ = ["COLUMNS", "KINDS", "LOOKS", "Bars"]

COLUMNS = ComponentRegistry("column", required=("description", "outputs", "kinds", "warmup", "look"))

KINDS = ("log_return", "price_level", "osc_0_100", "osc_signed", "ratio", "unit", "volume", "flag", "time", "target")
LOOKS = ("past", "future")


class Bars:
    """One coin in one frame: raw columns by name (`bars["close"]`), `ts` / `close_ts` (int64 ms), `n`, and
    `col(spec)` for another column (resolved by the engine that built this view)."""

    def __init__(self, name: str, frame: str, cols: Mapping[str, np.ndarray], frame_ms: int,
                 resolver: Callable[[Mapping], np.ndarray] | None = None):
        self.name, self.frame = name, frame
        self._cols = cols
        self.ts = np.asarray(cols["ts"], dtype=np.int64)
        self.close_ts = self.ts + int(frame_ms)
        self.n = len(self.ts)
        self._resolver = resolver

    def __getitem__(self, key: str) -> np.ndarray:
        return np.asarray(self._cols[key], dtype=np.float64)

    def __contains__(self, key: str) -> bool:
        return key in self._cols

    def col(self, spec: Mapping) -> np.ndarray:
        if self._resolver is None:
            raise RuntimeError(f"Bars({self.name}, {self.frame}) has no column resolver: build it through the engine")
        return self._resolver(spec)
