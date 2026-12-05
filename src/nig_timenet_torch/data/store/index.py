"""Sample index: which (coin, bar) pairs are samples, and which role (train / val / test) each belongs to.

PURPOSE:  `IndexSettings` (strict frozen: window, horizon, roles with stride / offset, embargo, qc_skip, gap_free,
          filters, coins, stats_bars) and `build_index(store, settings, filters, warmup) -> SampleIndex`, vectorised.
TAGS:     sample index, anchors, roles, stride, embargo, purge, time seal, qc skip, gap free, filters, warm-up, P4
PITFALLS: filters are NOT computed here: the caller passes one boolean array over the FrameView rows per filter spec
          (key `filter_key(spec)`), and the target validity comes from `horizon` alone (no anchor whose target bars
          pass the coin's end or touch a qc_skip bar); the channel (D2) wires the column engine in. Warm-up is a
          bar count over every named column (the max of their warmups), given by the caller. The anchor's close_ts
          decides the role; the seal compares the last TARGET bar (ts < seal). Roles must not share an anchor: the
          later role loses the anchors within `embargo` bars after the earlier role's end. `time` is in ms.
"""

import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.data_channel import SampleIndex
from nig_timenet_torch.data.store.frame_view import FrameView

__all__ = ["IndexSettings", "build_index", "filter_key", "to_ms", "gather_span", "span_ok"]

ROLE_KEYS = ("start", "end", "stride", "offset")
GAP_CHECK = "after_gap"


def to_ms(date) -> int:
    """UTC milliseconds of a date string / Timestamp (naive means UTC)."""
    t = pd.Timestamp(date)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return int((t - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(milliseconds=1))


def filter_key(spec) -> str:
    """The key of a filter spec in the `filters` dict of build_index: its canonical JSON."""
    return json.dumps(spec, sort_keys=True, separators=(",", ":"))


def _role(name: str, r: dict) -> dict:
    unknown = set(r) - set(ROLE_KEYS)
    if unknown or not {"start", "end"} <= set(r):
        raise ValueError(f"role {name!r}: keys must be start, end (required) and stride, offset; got {sorted(r)}")
    out = {"start": str(r["start"]), "end": str(r["end"]), "stride": int(r.get("stride", 1)),
           "offset": int(r.get("offset", 0))}
    if out["stride"] < 1 or not 0 <= out["offset"] < out["stride"]:
        raise ValueError(f"role {name!r}: need stride >= 1 and 0 <= offset < stride, got {out['stride']}, "
                         f"{out['offset']}")
    if to_ms(out["start"]) >= to_ms(out["end"]):
        raise ValueError(f"role {name!r}: start {out['start']} must be before end {out['end']}")
    return out


@dataclass(frozen=True)
class IndexSettings:
    """What build_index selects. `window` and `horizon` are required; `roles` maps a role name to
    {start, end (UTC dates, end exclusive), stride, offset}."""
    window: int
    horizon: int
    roles: dict
    frame: str = "4h"
    grid_anchor: str = "1970-01-01"
    embargo: int | None = None            # bars; None = max(window, stats_bars) + horizon
    qc_skip: tuple = ("stale", "bad_ohlc", "bad_volume", "off_grid")
    gap_free: bool = True
    filters: tuple = field(default_factory=tuple)   # boolean column specs {"name", "params"}
    coins: tuple = ()                     # subset of the store's coins; empty = all
    stats_bars: int = 0                   # normaliser span; the gather needs max(window, stats_bars) bars

    def __post_init__(self):
        for n in ("window", "horizon"):
            if int(getattr(self, n)) < 1:
                raise ValueError(f"IndexSettings.{n} must be >= 1, got {getattr(self, n)!r}")
        if self.stats_bars < 0 or (self.embargo is not None and self.embargo < 0):
            raise ValueError("IndexSettings: stats_bars and embargo must be >= 0")
        if not self.roles:
            raise ValueError("IndexSettings.roles must name at least one role")
        object.__setattr__(self, "roles", {k: _role(k, dict(v)) for k, v in dict(self.roles).items()})
        for n in ("qc_skip", "filters", "coins"):
            object.__setattr__(self, n, tuple(getattr(self, n)))
        to_ms(self.grid_anchor)

    @property
    def embargo_bars(self) -> int:
        return gather_span(self) + self.horizon if self.embargo is None else int(self.embargo)

    @classmethod
    def from_dict(cls, d: dict, *, strict: bool = True) -> "IndexSettings":
        return cfg.from_dict(cls, d, strict=strict)

    def to_dict(self) -> dict:
        return cfg.to_dict(self)

    def updated(self, patch: dict | None = None, /, **changes) -> "IndexSettings":
        return cfg.updated(self, patch, **changes)


def gather_span(s: IndexSettings) -> int:
    """Bars gathered up to and including the anchor: max(window, stats_bars)."""
    return max(s.window, s.stats_bars)


def _cum(mask: np.ndarray) -> np.ndarray:
    """cum[i] = number of True in mask[:i] (length n + 1): a count over rows [lo, hi] is cum[hi+1] - cum[lo]."""
    return np.r_[0, np.cumsum(mask, dtype=np.int64)]


def _coin_bounds(view: FrameView) -> tuple[np.ndarray, np.ndarray]:
    """Per row: the first row and one past the last row of its coin."""
    lo, hi = np.zeros(view.n, dtype=np.int64), np.zeros(view.n, dtype=np.int64)
    for name in view.coins:
        a, b = view.span(name)
        lo[a:b], hi[a:b] = a, b
    return lo, hi


def _clean_spans(view: FrameView, s: IndexSettings, first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """For spans of rows [first, last]: no qc_skip bar anywhere, and (gap_free) no after_gap bar after the first row."""
    skip = np.zeros(view.n, dtype=bool)
    for check in s.qc_skip:
        skip |= view.qc(check)
    cs = _cum(skip)
    clean = (cs[last + 1] - cs[first]) == 0
    if s.gap_free:
        cg = _cum(view.qc(GAP_CHECK))
        clean &= (cg[last + 1] - cg[first + 1]) == 0                  # the first row may follow a gap
    return clean


def span_ok(view: FrameView, s: IndexSettings, warmup: int, seal_ms: int) -> np.ndarray:
    """bool[rows]: the row can be an anchor. Window [a-S+1 .. a] and target [a+1 .. a+h] inside the coin, after the
    warm-up, the last target bar opening before the seal, no skipped / gap bar inside the span."""
    rows = np.arange(view.n, dtype=np.int64)
    lo_coin, hi_coin = _coin_bounds(view)
    first, last = rows - gather_span(s) + 1, rows + s.horizon
    ok = (first >= lo_coin + max(int(warmup), 0)) & (last < hi_coin)
    idx = np.flatnonzero(ok)
    keep = view.ts[last[idx]] < seal_ms
    keep &= _clean_spans(view, s, first[idx], last[idx])
    ok[idx] = keep
    return ok


def _role_masks(view: FrameView, s: IndexSettings, base_ok: np.ndarray) -> dict[str, np.ndarray]:
    """name -> bool[rows]: the anchors of each role (window of time, stride / offset on the epoch grid, purge)."""
    g = (view.ts - to_ms(s.grid_anchor)) // view.frame_ms
    spec = {k: (to_ms(r["start"]), to_ms(r["end"]), r["stride"], r["offset"]) for k, r in s.roles.items()}
    order = sorted(spec, key=lambda k: spec[k][:2])
    out, earlier = {}, []
    embargo_ms = s.embargo_bars * view.frame_ms
    for name in order:
        start, end, stride, offset = spec[name]
        m = base_ok & (view.close_ts >= start) & (view.close_ts < end) & (g % stride == offset)
        for prior_end in earlier:                # purge: nothing within `embargo` bars after an earlier role's end
            m &= view.close_ts >= prior_end + embargo_ms
        out[name] = m
        earlier.append(end)
    return {k: out[k] for k in s.roles}


def build_index(store, settings: IndexSettings, filters: dict | None = None, warmup: int = 0) -> SampleIndex:
    """The SampleIndex of `settings` over `store` (a RawStore or a FrameView of the settings' frame).

    `filters`: {filter_key(spec): bool[rows of the FrameView]}, one per spec of settings.filters, nothing else;
    `warmup`: bars before the first valid value of the named columns (the max over them). Anchors are sorted by row;
    `coin` = the coin's position in the store; `time` = the anchor's close_ts in ms."""
    view = store if isinstance(store, FrameView) else FrameView(store, settings.frame)
    if view.frame != settings.frame:
        raise ValueError(f"the FrameView is of frame {view.frame!r}, the settings say {settings.frame!r}")
    filters = dict(filters or {})
    need = {filter_key(f) for f in settings.filters}
    if set(filters) != need:
        raise ValueError(f"filters must hold exactly the arrays of settings.filters; missing "
                         f"{sorted(need - set(filters))}, unexpected {sorted(set(filters) - need)}")
    unknown = [c for c in settings.coins if c not in view.coins]
    if unknown:
        raise KeyError(f"unknown coin(s) {unknown}; the store has {list(view.coins)[:8]}...")
    ok = span_ok(view, settings, warmup, to_ms(view.store.manifest["time_seal"]))
    for key, arr in filters.items():
        arr = np.asarray(arr)
        if arr.shape != (view.n,) or arr.dtype != bool:
            raise ValueError(f"filter {key}: expected bool array of shape ({view.n},), got {arr.dtype} {arr.shape}")
        ok &= arr
    if settings.coins:
        ok &= np.isin(view.coin, [view.coins.index(c) for c in settings.coins])
    masks = _role_masks(view, settings, ok)
    anchor = np.flatnonzero(np.logical_or.reduce(list(masks.values())))
    roles = {k: np.flatnonzero(m[anchor]) for k, m in masks.items()}
    return SampleIndex(anchor, view.coin[anchor], view.close_ts[anchor], roles)
