"""Path labels for a built dataset

PURPOSE: Add ``path_close`` (n, K) = close of the k-th base bar after the entry / entry - 1 to a built
    dataset, from its own last_candles (no rebuild), and drop the rows whose K-th bar is not known.
TAGS: path labels, path close, add path labels, retro fit, last candles, label end, no rebuild
PITFALLS: needs the closes of bars 1..K: they come from the rows of the same coin that sit on those bars (their last
    close) or whose horizon lands there (their future close), so a stride > 1 or a filtered bar leaves holes and the
    row is dropped; call it on the loaded artifact BEFORE retarget (a retargeted dataset is refused).

``TargetSettings.path_bars`` builds the same array inside the pipeline (data.windows.path_returns); this is the same
label for an artifact that is already on disk. The entry is the row's own last close (``last_candles`` column 2, the
entry the close target uses), c_k the close of the bar k bars after the row's bar. A row whose K bars are not all
known is DROPPED (the pipeline drops a window whose future has a gap or leaves the data the same way): ``asset_bounds``
are re-tiled and every row array is cut, as the time seal does. ``path_bars`` is stamped so that every label end
(data_io.split_plan.sample_times) is ts + (max(horizon, K) + 1) bars.

    python -m nig_timenet_torch.data.path_labels SRC DST [--bars 5] [--overwrite]
"""

import copy
import sys
import time

import numpy as np
import pandas as pd

from nig_timenet_torch.core.label_time import PATH_KEY, TRAIL_VOL_KEY
from nig_timenet_torch.core.schema import LAST_COLUMN_INDEX, TS_COL
from nig_timenet_torch.data.derive import load_source, make_parser, print_record, write_derived

__all__ = ["add_path_labels", "close_at_offsets", "add_path_labels_artifact", "main", "add_extreme_labels",
           "add_trailing_vol"]

DERIVATION_JSON = "path_labels.json"

_CLOSE, _FUTURE = LAST_COLUMN_INDEX["last_close"], LAST_COLUMN_INDEX["future_close"]
#: (the column a row ending on the bar knows, the column of the row ``horizon`` bars earlier) of each extreme
_EXTREME_COLS = {"path_high": (LAST_COLUMN_INDEX["last_high"], LAST_COLUMN_INDEX["future_high_max"]),
                 "path_low": (LAST_COLUMN_INDEX["last_low"], LAST_COLUMN_INDEX["future_low_min"])}


def close_at_offsets(ts: np.ndarray, last_close: np.ndarray, future_close: np.ndarray, horizon: int, bar_ns: int,
                     k: int) -> np.ndarray:
    """(n, k) closes of the bars 1..k after each row of ONE coin (NaN where no row of the coin knows that bar).

    A bar's close is known from the row that ends on it (``last_close``) or the row ``horizon`` bars earlier
    (``future_close``); both are looked up by exact time."""
    t = np.concatenate([ts, ts + int(horizon) * bar_ns])
    c = np.concatenate([last_close, future_close])
    keep = ~np.isnan(c)
    t, c = t[keep], c[keep]
    order = np.argsort(t, kind="stable")
    t, c = t[order], c[order]
    want = ts[:, None] + bar_ns * np.arange(1, k + 1)[None, :]
    pos = np.clip(np.searchsorted(t, want), 0, max(len(t) - 1, 0))
    found = (t[pos] == want) if len(t) else np.zeros(want.shape, bool)
    return np.where(found, c[pos] if len(t) else np.nan, np.nan)


def _cut(dataset: dict, keep: np.ndarray) -> dict:
    """``dataset`` with only the rows ``keep`` (every array of one row per sample), ``asset_bounds`` re-tiled."""
    n = len(keep)
    out, bounds, pos = {}, [], 0
    for b in dataset["asset_bounds"]:
        cnt = int(keep[b["start"]:b["end"]].sum())
        if cnt:
            bounds.append({**b, "start": pos, "end": pos + cnt})
            pos += cnt
    for k, v in dataset.items():
        out[k] = v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v
    out["asset_bounds"] = bounds
    return out


def add_path_labels(dataset: dict, k: int, *, min_keep: float = 0.5) -> tuple[dict, dict]:
    """(dataset with ``path_close`` (n', k) float32 and ``path_bars`` = k, report). Rows whose k bars are not all
    known are dropped; fewer than ``min_keep`` of the rows left raises (a stride > 1 artifact cannot be extended).

    Same label as ``TargetSettings.path_bars`` = k: ``path_close[i, j-1] = close(bar j after the entry) / entry - 1``,
    float32, unscaled, unclipped. Report: ``rows_before``, ``rows_after``, ``dropped_per_coin`` (name -> rows),
    ``known_share`` (per bar offset, over the input rows)."""
    if k < 1:
        raise ValueError(f"add_path_labels: k must be >= 1, got {k}")
    if PATH_KEY in dataset:
        raise ValueError(f"the dataset already has {PATH_KEY!r} (path_bars={dataset.get('path_bars')})")
    if "pipeline_targets" in dataset:
        raise ValueError("add_path_labels: call it on the loaded artifact, before retarget (the pipeline's y copy "
                         "would not be cut with the rows)")
    last = np.asarray(dataset["last_candles"])
    n = len(last)
    bar_ns = int(pd.Timedelta(dataset["base_tf"]).value)
    horizon = int(dataset["forecast_horizon"])
    close = np.full((n, k), np.nan)
    for b in dataset["asset_bounds"]:
        s = slice(b["start"], b["end"])
        close[s] = close_at_offsets(last[s, TS_COL].astype(np.int64), last[s, _CLOSE], last[s, _FUTURE], horizon,
                                    bar_ns, k)
    path = (close / last[:, _CLOSE][:, None] - 1.0)
    known = ~np.isnan(path)
    keep = known.all(axis=1)
    if keep.sum() < min_keep * n:
        raise ValueError(f"add_path_labels: only {int(keep.sum())} of {n} rows have all {k} bars known (stride "
                         f"{dataset.get('stride')}, horizon {horizon}): rebuild the artifact with "
                         "TargetSettings.path_bars instead")
    report = {"rows_before": n, "rows_after": int(keep.sum()),
              "known_share": [float(x) for x in known.mean(axis=0)],
              "dropped_per_coin": {b["name"]: int((~keep[b["start"]:b["end"]]).sum())
                                   for b in dataset["asset_bounds"]}}
    out = _cut(dataset, keep) if not keep.all() else dict(dataset)
    out[PATH_KEY] = path[keep].astype("float32")
    out["path_bars"] = int(k)
    if isinstance(out.get("data_settings"), dict):          # keep the recorded build settings true to the arrays
        ds = copy.deepcopy(out["data_settings"])
        ds.setdefault("targets", {})["path_bars"] = int(k)
        out["data_settings"] = ds
    return out, report


def add_extreme_labels(dataset: dict) -> dict:
    """``dataset`` (with ``path_close``) plus ``path_high`` / ``path_low`` (n, k): the high / low of bar j after the
    entry / entry - 1, for the same rows and k (DIR "deep side", owner 2026-12-17: which way the price went further,
    a shooting star or a hammer). A bar's extreme comes from the row that ends on it (``last_high`` / ``last_low``),
    or, with horizon 1, from the row one bar earlier (``future_high_max`` / ``future_low_min``); a bar whose extreme
    no row knows takes its close (a bound: high >= close >= low), counted in ``path_high_filled`` /
    ``path_low_filled``."""
    if PATH_KEY not in dataset:
        raise ValueError("add_extreme_labels needs the path labels first (add_path_labels)")
    k = int(dataset["path_bars"])
    if int(dataset["forecast_horizon"]) != 1:
        raise ValueError("add_extreme_labels reads one bar's extremes from future_high_max / future_low_min: "
                         "horizon 1 only")
    last = np.asarray(dataset["last_candles"])
    bar_ns = int(pd.Timedelta(dataset["base_tf"]).value)
    out = dict(dataset)
    for key, (own, fut) in _EXTREME_COLS.items():
        v = np.full((len(last), k), np.nan)
        for b in dataset["asset_bounds"]:
            s = slice(b["start"], b["end"])
            v[s] = close_at_offsets(last[s, TS_COL].astype(np.int64), last[s, own], last[s, fut], 1, bar_ns, k)
        rel = v / last[:, _CLOSE][:, None] - 1.0
        missing = np.isnan(rel)          # no row knows that bar's extreme: its close (always known here) stands in
        out[f"{key}_filled"] = int(missing.sum())
        out[key] = np.where(missing, np.asarray(dataset[PATH_KEY], np.float64), rel).astype("float32")
    return out


def add_trailing_vol(dataset: dict, window: int) -> dict:
    """``dataset`` plus ``trail_vol`` (n,): the sd of the coin's last ``window`` one-bar log returns of the close up to
    and including the entry bar (only bars at or before the entry: known at the entry). Read from the rows of the same
    coin that end on those bars; a row with fewer than ``window`` // 2 known returns gets the coin's median."""
    last = np.asarray(dataset["last_candles"])
    bar_ns = int(pd.Timedelta(dataset["base_tf"]).value)
    out = np.full(len(last), np.nan)
    for b in dataset["asset_bounds"]:
        s = slice(b["start"], b["end"])
        ts, c = last[s, TS_COL].astype(np.int64), last[s, _CLOSE]
        order = np.argsort(ts, kind="stable")
        t_sorted, c_sorted = ts[order], c[order]
        want = ts[:, None] - bar_ns * np.arange(window, -1, -1)[None, :]          # bars entry-W .. entry
        pos = np.clip(np.searchsorted(t_sorted, want), 0, max(len(t_sorted) - 1, 0))
        found = t_sorted[pos] == want
        closes = np.where(found, c_sorted[pos], np.nan)
        r = np.diff(np.log(closes), axis=1)
        enough = np.isfinite(r).sum(axis=1) >= max(2, window // 2)
        sd = np.where(enough, np.nanstd(np.where(np.isfinite(r), r, np.nan), axis=1), np.nan)
        med = np.nanmedian(sd) if np.isfinite(sd).any() else 0.0
        out[s] = np.where(np.isfinite(sd), sd, med)
    res = dict(dataset)
    res[TRAIL_VOL_KEY] = out.astype("float32")
    return res


def add_path_labels_artifact(src, dst, k: int, *, overwrite: bool = False, min_keep: float = 0.5,
                             extremes: bool = False, trail: int = 0) -> dict:
    """Write ``dst``: the contract artifact ``src`` plus ``path_close`` (n', k) and ``path_bars`` (``add_path_labels``;
    the rows whose k bars are not known are left out, the time seal is applied again with the longer label), then
    ``dst/path_labels.json`` (source and new fingerprint, rows before / after, the share known per bar). No candles
    are read: only the artifact itself. Returns the derivation record."""
    t0 = time.monotonic()
    man, ds = load_source(src)
    new, report = add_path_labels(ds, k, min_keep=min_keep)
    if extremes:
        new = add_extreme_labels(new)
    if trail:
        new = add_trailing_vol(new, trail)
    kept = {b["name"]: b["end"] - b["start"] for b in new["asset_bounds"]}
    record = {"path_bars": k, "extremes": bool(extremes), "trail": int(trail),
              **{key: report[key] for key in ("rows_before", "rows_after", "known_share")},
              "coins_dropped": sorted(set(report["dropped_per_coin"]) - set(kept)),
              "per_coin": {n: {"dropped": d} for n, d in report["dropped_per_coin"].items()},
              "seconds": time.monotonic() - t0}
    return write_derived(src, dst, man, new, overwrite=overwrite, derivation_json=DERIVATION_JSON, record=record,
                         producer=f"nig_timenet_torch.data.path_labels (on {man.data_fingerprint})")


def main(argv: list[str] | None = None) -> int:
    ap = make_parser("python -m nig_timenet_torch.data.path_labels", __doc__, cache=False, workers=False)
    ap.add_argument("--bars", type=int, default=5, help="K: the number of bars after the entry (default 5)")
    ap.add_argument("--min-keep", type=float, default=0.5, help="refuse below this share of rows kept")
    ap.add_argument("--extremes", action="store_true", help="also path_high / path_low (each bar's high / low)")
    ap.add_argument("--trail", type=int, default=0, help="also trail_vol: sd of the last W one-bar returns (0 = no)")
    a = ap.parse_args(argv)
    print_record(add_path_labels_artifact(a.src, a.dst, a.bars, overwrite=a.overwrite, min_keep=a.min_keep,
                                          extremes=a.extremes, trail=a.trail))
    return 0


if __name__ == "__main__":
    sys.exit(main())
