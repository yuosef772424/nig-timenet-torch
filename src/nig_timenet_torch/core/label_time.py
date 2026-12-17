"""Label time

PURPOSE: The two times a window's label has, named once: the OPEN of the label's last bar (the time seal asks
    about it) and the CLOSE of that bar (when the label is known: purging asks about it).
TAGS: label time, label bar open, label bar close, label bars, path labels, time seal, purge, leakage, rule d1, rule d2
PITFALLS: for bar-aligned data ``open < seal  <=>  close <= seal`` (close = open + one bar), so the seal check on
    the open and the purge check on the close agree; use the open for the seal (writer, loader) and the close for
    purging (split plan, the vision slice's seal) and never mix them inside one comparison. ``ts`` is the window's
    last bar OPEN time (``last_candles`` timestamp), ``horizon`` the dataset's forecast_horizon in bars; a dataset with
    path labels (``path_bars`` K) has ``label_bars`` = max(horizon, K): ask that, never ``forecast_horizon`` alone.
"""

__all__ = ["label_bar_open", "label_bar_close", "label_bars", "PATH_KEY", "EXTREME_KEYS", "TRAIL_VOL_KEY"]

#: Key of the path labels in a dataset dict and in the label dict ``y`` a run hands the trainer: (n, K) float32,
#: ``close[t + k] / close[t] - 1`` for k = 1..K (``TargetSettings.path_bars`` = K).
PATH_KEY = "path_close"
#: the high and the low of each of the same K bars against the entry (data.path_labels --extremes; DIR "deep side")
EXTREME_KEYS = ("path_high", "path_low")
#: the coin's trailing per-bar volatility at the entry (data.path_labels --trail W; known at the entry, not a label)
TRAIL_VOL_KEY = "trail_vol"


def label_bars(dataset: dict) -> int:
    """Bars after the entry that any label of ``dataset`` depends on: ``max(forecast_horizon, path_bars)``
    (``path_bars`` is absent or 0 in a dataset without path labels, then this is ``forecast_horizon``)."""
    return max(int(dataset["forecast_horizon"]), int(dataset.get("path_bars") or 0))


def label_bar_open(ts, horizon: int, bar_ns: int):
    """OPEN time (ns) of the label's last bar: ``ts + horizon * bar`` (scalar or numpy array)."""
    return ts + int(horizon) * int(bar_ns)


def label_bar_close(ts, horizon: int, bar_ns: int):
    """CLOSE time (ns) of the label's last bar = when the label is known: ``ts + (horizon + 1) * bar``."""
    return ts + (int(horizon) + 1) * int(bar_ns)
