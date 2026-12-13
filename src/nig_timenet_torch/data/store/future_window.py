"""future_window: the forward windows of a bar series, shared by the target columns.

PURPOSE:  `forward_reduce(x, h, reducer)`: for every row t the reducer over x[t+1 .. t+h] (NaN where the window leaves
          the series), and `forward_at(x, h)`: x[t+h] (NaN past the end). Pure numpy, no copy of the series.
TAGS:     future window, forward max, forward min, horizon, target helper, sliding window, look future, P4
PITFALLS: row t itself is never inside its window (the entry is the close at t, read by the caller); a series
          shorter than h gives all NaN; the helpers see ROWS, never time: a gap in the timestamps is the sample
          index's business (gap_free and qc_skip), not theirs.
"""

import numpy as np

__all__ = ["forward_reduce", "forward_at"]


def forward_reduce(x: np.ndarray, h: int, reducer) -> np.ndarray:
    """``reducer(x[t+1 .. t+h], axis=1)`` for every row t; NaN where t + h >= len(x)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(len(x), np.nan)
    if h < 1:
        raise ValueError(f"forward_reduce: h must be >= 1, got {h}")
    if len(x) > h:
        view = np.lib.stride_tricks.sliding_window_view(x[1:], h)   # view[t] = x[t+1 .. t+h]
        out[: len(view)] = reducer(view, axis=1)
    return out


def forward_at(x: np.ndarray, h: int) -> np.ndarray:
    """``x[t+h]`` for every row t; NaN where t + h >= len(x)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.full(len(x), np.nan)
    if h < 1:
        raise ValueError(f"forward_at: h must be >= 1, got {h}")
    if len(x) > h:
        out[: len(x) - h] = x[h:]
    return out
