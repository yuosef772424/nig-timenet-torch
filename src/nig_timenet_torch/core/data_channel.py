"""The data channel contract (tier 0): what model, trainer and evaluation see of the data, never the pipeline behind it.

PURPOSE:  The four-member DataChannel Protocol (spec, index, fit, batch) with its ChannelSpec, SampleIndex (roles and
          deterministic shards), Batch, plus `stack` and the conformance check `check_channel`.
TAGS:     data channel, ChannelSpec, SampleIndex, Batch, shard, conformance check, protocol, contract, tier 0
PITFALLS: ChannelSpec lists become tuples and its fingerprint is a canonical JSON hash: add a field only with a
          default that keeps old values stable in meaning. SampleIndex.select drops the roles (positions change);
          `anchor` is the row of the sample's LAST bar in its store. Shards are disjoint and cover the index, but
          phase shards of one coin overlap in time (they are not independent data). check_channel reports every
          problem as text and never raises for a bad channel.

Plan: docs/plans/2026-12-05-data-pipeline-v2.md section 6 (the channel is the only thing other sections see).
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import Protocol, runtime_checkable

import numpy as np
import torch

__all__ = ["ChannelSpec", "SampleIndex", "Batch", "DataChannel", "stack", "check_channel", "SHARD_BY"]

META_KEYS = ("anchor", "coin", "time")


@dataclass(frozen=True)
class ChannelSpec:
    """What a model is built from and what a run identity hashes."""
    inputs: tuple[str, ...]
    window: int
    label_keys: tuple[str, ...]
    timeframes: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    normalizer: str = ""
    store_fingerprint: str = ""

    def __post_init__(self):
        for name in ("inputs", "label_keys", "timeframes", "extra"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "window", int(self.window))

    def fingerprint(self) -> str:
        """sha256 hex of the canonical JSON (sorted keys) of every field."""
        payload = {f.name: getattr(self, f.name) for f in fields(self)}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _as(name: str, a, dtype) -> np.ndarray:
    arr = np.asarray(a)
    if arr.ndim != 1:
        raise ValueError(f"SampleIndex.{name} must be 1-D, got shape {arr.shape}")
    return arr.astype(dtype, copy=False)


@dataclass(frozen=True, eq=False)
class SampleIndex:
    """The samples of a channel: anchor row (int64), coin id (int32), time of the last bar (int64 ns UTC), and named
    roles (name -> int64 positions into these arrays)."""
    anchor: np.ndarray
    coin: np.ndarray
    time: np.ndarray
    roles: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "anchor", _as("anchor", self.anchor, np.int64))
        object.__setattr__(self, "coin", _as("coin", self.coin, np.int32))
        object.__setattr__(self, "time", _as("time", self.time, np.int64))
        n = len(self.anchor)
        if not (len(self.coin) == n == len(self.time)):
            raise ValueError(f"SampleIndex arrays differ in length: anchor {n}, coin {len(self.coin)}, "
                             f"time {len(self.time)}")
        roles = {}
        for name, pos in dict(self.roles).items():
            p = _as(f"roles[{name!r}]", pos, np.int64)
            if len(p) and (p.min() < 0 or p.max() >= n):
                raise ValueError(f"SampleIndex role {name!r} has positions outside [0, {n})")
            roles[name] = p
        object.__setattr__(self, "roles", roles)

    def __len__(self) -> int:
        return len(self.anchor)

    def select(self, pos) -> "SampleIndex":
        """The samples at positions ``pos`` (no roles: positions are renumbered)."""
        p = np.asarray(pos, dtype=np.int64)
        return SampleIndex(self.anchor[p], self.coin[p], self.time[p])

    def role(self, name: str) -> "SampleIndex":
        if name not in self.roles:
            raise KeyError(f"unknown role {name!r}; known roles: {sorted(self.roles)}")
        return self.select(self.roles[name])

    def shard(self, n: int, by: str = "phase") -> list["SampleIndex"]:
        """``n`` disjoint SampleIndex covering every position. phase: within a coin, by time, rank % n; coin: the i-th
        sorted coin id goes to shard i % n; time: n contiguous blocks of the sorted unique times."""
        if by not in SHARD_BY:
            raise ValueError(f"unknown shard kind {by!r}; known: {list(SHARD_BY)}")
        if not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"shard count must be an int >= 1, got {n!r}")
        which = SHARD_BY[by](self, n)
        return [self.select(np.flatnonzero(which == k)) for k in range(n)]


def _shard_phase(ix: "SampleIndex", n: int) -> np.ndarray:
    """Within each coin, its samples ordered by time: rank % n (neighbouring anchors go to different shards)."""
    total = len(ix)
    which = np.zeros(total, dtype=np.int64)
    order = np.lexsort((np.arange(total), ix.time, ix.coin))   # coin, then time, then position
    coins = ix.coin[order]
    start = np.r_[0, np.flatnonzero(np.diff(coins)) + 1] if total else np.zeros(0, dtype=np.int64)
    first = np.repeat(start, np.diff(np.r_[start, total]))
    which[order] = (np.arange(total) - first) % n
    return which


def _shard_coin(ix: "SampleIndex", n: int) -> np.ndarray:
    """The i-th sorted coin id goes to shard i % n (a shard holds whole coins)."""
    return np.searchsorted(np.unique(ix.coin), ix.coin).astype(np.int64) % n


def _shard_time(ix: "SampleIndex", n: int) -> np.ndarray:
    """n contiguous blocks of the sorted unique times (near-equal counts of unique times)."""
    uniq = np.unique(ix.time)
    block = np.empty(len(uniq), dtype=np.int64)
    for k, chunk in enumerate(np.array_split(np.arange(len(uniq)), n)):
        block[chunk] = k
    return block[np.searchsorted(uniq, ix.time)]


#: how a SampleIndex is split into shards: name -> fn(index, n) -> shard number per position
SHARD_BY = {"phase": _shard_phase, "coin": _shard_coin, "time": _shard_time}


@dataclass(frozen=True)
class Batch:
    """One batch: x (B, window, len(inputs)), y {label_key: (B,)}, meta {anchor, coin, time: (B,)}, extra tensors."""
    x: torch.Tensor
    y: Mapping[str, torch.Tensor]
    meta: Mapping[str, torch.Tensor]
    extra: Mapping[str, torch.Tensor] = field(default_factory=dict)


@runtime_checkable
class DataChannel(Protocol):
    """Exactly four members; explain / stack / save are plain functions over them."""
    spec: ChannelSpec

    def index(self) -> SampleIndex: ...

    def fit(self, train: SampleIndex) -> dict: ...

    def batch(self, ix: np.ndarray, device="cpu") -> Batch: ...


def stack(batches: Sequence[Batch]) -> Batch:
    """The batches along a new leading axis K (K models at once); keys and shapes must agree, else ValueError."""
    if not batches:
        raise ValueError("stack: no batches")
    first = batches[0]
    for i, b in enumerate(batches[1:], 1):
        for part in ("y", "meta", "extra"):
            if set(getattr(b, part)) != set(getattr(first, part)):
                raise ValueError(f"stack: batch {i} has different {part} keys "
                                 f"{sorted(getattr(b, part))} != {sorted(getattr(first, part))}")
        pairs = [(b.x, first.x)] + [(getattr(b, p)[k], getattr(first, p)[k]) for p in ("y", "meta", "extra")
                                    for k in getattr(first, p)]
        if any(a.shape != c.shape for a, c in pairs):
            raise ValueError(f"stack: batch {i} has different shapes from batch 0")

    def cat(get):
        return torch.stack([get(b) for b in batches])
    return Batch(cat(lambda b: b.x), {k: cat(lambda b, k=k: b.y[k]) for k in first.y},
                 {k: cat(lambda b, k=k: b.meta[k]) for k in first.meta},
                 {k: cat(lambda b, k=k: b.extra[k]) for k in first.extra})


def _same(a: Mapping, b: Mapping) -> bool:
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


def check_channel(channel, *, n_rows: int = 8, seed: int = 0) -> list[str]:
    """Every way ``channel`` breaks the DataChannel contract, as text (empty list = it conforms)."""
    problems: list[str] = []
    missing = [m for m in ("spec", "index", "fit", "batch") if not hasattr(channel, m)]
    if missing:
        return [f"missing protocol members: {missing}"]
    spec = channel.spec
    if not isinstance(spec, ChannelSpec):
        return [f"spec is {type(spec).__name__}, not a ChannelSpec"]
    try:
        index = channel.index()
    except Exception as e:
        return [f"index() raised {type(e).__name__}: {e}"]
    if not isinstance(index, SampleIndex):
        return [f"index() returned {type(index).__name__}, not a SampleIndex"]
    if len(index) == 0:
        return ["index() is empty"]
    ix = np.sort(np.random.default_rng(seed).choice(len(index), size=min(n_rows, len(index)), replace=False))
    try:
        b = channel.batch(ix, "cpu")
        again = channel.batch(ix, "cpu")
    except Exception as e:
        return problems + [f"batch() raised {type(e).__name__}: {e}"]
    n = len(ix)
    want_x = (n, spec.window, len(spec.inputs))
    if not isinstance(b, Batch):
        return problems + [f"batch() returned {type(b).__name__}, not a Batch"]
    if b.x.dtype != torch.float32 or tuple(b.x.shape) != want_x:
        problems.append(f"x must be float32 {want_x}, got {b.x.dtype} {tuple(b.x.shape)}")
    if set(b.y) != set(spec.label_keys):
        problems.append(f"y keys {sorted(b.y)} != spec.label_keys {sorted(spec.label_keys)}")
    for k, v in b.y.items():
        if v.dtype != torch.float32 or tuple(v.shape) != (n,):
            problems.append(f"y[{k!r}] must be float32 ({n},), got {v.dtype} {tuple(v.shape)}")
    absent = [k for k in META_KEYS if k not in b.meta]
    if absent:
        problems.append(f"meta lacks keys {absent}")
    for k, v in b.meta.items():
        if tuple(v.shape) != (n,):
            problems.append(f"meta[{k!r}] must have shape ({n},), got {tuple(v.shape)}")
    if "anchor" in b.meta and tuple(b.meta["anchor"].shape) == (n,) and not np.array_equal(
            b.meta["anchor"].cpu().numpy(), index.anchor[ix]):
        problems.append("meta['anchor'] differs from index().anchor[ix]")
    bad_extra = sorted(set(b.extra) - set(spec.extra))
    if bad_extra:
        problems.append(f"extra keys {bad_extra} are not declared in spec.extra {list(spec.extra)}")
    if not (torch.equal(b.x, again.x) and _same(b.y, again.y) and _same(b.meta, again.meta)
            and _same(b.extra, again.extra)):
        problems.append("the same ix gave different tensors (batch() is not deterministic)")
    try:
        train = index.role(next(iter(index.roles))) if index.roles else index
        json.dumps(channel.fit(train))
    except Exception as e:
        problems.append(f"fit() failed or is not JSON-serialisable: {type(e).__name__}: {e}")
    return problems
