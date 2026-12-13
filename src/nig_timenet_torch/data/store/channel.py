"""StoreChannel (P6): the DataChannel over the column store, plus the prepared mode (saved batches) and explain.

PURPOSE:  `StoreChannel(ChannelSettings)` gathers windows from the column files, normalises them, serves Batches;
          `save_batches` / `SavedChannel` are the prepared mode (memmap files); `explain` shows one sample.
TAGS:     store channel, DataChannel, batch, gather, normalizer fit, prepared mode, saved batches, explain, device, P6
PITFALLS: ChannelSettings.normalizer params `window` / `stats_bars` are FILLED from the index when absent and a
          different value raises; the store is built once (build_samples) and ONLY the named input/target outputs are
          loaded, as one float32 [rows, C] tensor on `device` (pinned when cpu and cuda exist); batch() works before
          fit() with state {} (right for the four stateless normalisers; a stateful one must raise on its own);
          y keys are the OUTPUT names of the targets (two equal names raise); entry_price is float64 raw close at the
          anchor; x holds NaN where a column is NaN (the sample index only skips warm-up and qc bars); the column cache
          is keyed by the store fingerprint, not by the data bytes (edit raw bars -> rebuild cols).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core import config as cfg
from nig_timenet_torch.core.data_channel import Batch, ChannelSpec, SampleIndex
from nig_timenet_torch.data.store import column_engine as eng
from nig_timenet_torch.data.store.columns import COLUMNS
from nig_timenet_torch.data.store.frame_view import FrameView
from nig_timenet_torch.data.store.index import IndexSettings, gather_span
from nig_timenet_torch.data.store.normalize import apply_normalizer, fit_normalizer
from nig_timenet_torch.data.store.reader import open_store
from nig_timenet_torch.data.store.sample_set import build_samples

__all__ = ["ChannelSettings", "StoreChannel", "SavedChannel", "save_batches", "explain", "positions_of"]

DEVICES = ("cpu", "cuda")
FILES = ("x", "y", "anchor", "coin", "time", "entry_price")


@dataclass(frozen=True)
class ChannelSettings:
    """What a StoreChannel serves. `index` is an IndexSettings dict, `inputs` / `targets` column specs, `normalizer`
    a normaliser spec {"name", "params"} (window / stats_bars filled from the index)."""
    store: str = ""
    index: dict = field(default_factory=dict)
    inputs: tuple = ()
    targets: tuple = ()
    normalizer: dict = field(default_factory=lambda: {"name": "window_scale"})
    device: str = "cpu"
    fit_samples: int = 4096
    seed: int = 0

    def __post_init__(self):
        for n in ("inputs", "targets"):
            object.__setattr__(self, n, tuple(getattr(self, n)))
        if self.device not in DEVICES:
            raise ValueError(f"ChannelSettings.device must be one of {DEVICES}, got {self.device!r}")
        if self.fit_samples < 1:
            raise ValueError(f"ChannelSettings.fit_samples must be >= 1, got {self.fit_samples}")
        if not self.inputs or not self.targets:
            raise ValueError("ChannelSettings needs at least one input and one target column")
        object.__setattr__(self, "normalizer", _fill_normalizer(self.normalizer, self.index_settings()))

    def index_settings(self) -> IndexSettings:
        return IndexSettings.from_dict(self.index)

    @classmethod
    def from_dict(cls, d: dict, *, strict: bool = True) -> "ChannelSettings":
        return cfg.from_dict(cls, d, strict=strict)

    def to_dict(self) -> dict:
        return cfg.to_dict(self)

    def updated(self, patch: dict | None = None, /, **changes) -> "ChannelSettings":
        return cfg.updated(self, patch, **changes)


def _fill_normalizer(spec: dict, ix: IndexSettings) -> dict:
    """The normaliser spec with window / stats_bars taken from the index; a given value that differs raises."""
    params = dict(spec.get("params", {}))
    for key, want in (("window", ix.window), ("stats_bars", ix.stats_bars)):
        if params.setdefault(key, want) != want:
            raise ValueError(f"normalizer params.{key} = {params[key]} but the index says {want}: drop it from the "
                             "normalizer (it is filled from the index) or change the index")
    return {"name": spec["name"], "params": params}


def _check_device(device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ChannelSettings.device is 'cuda' but torch.cuda.is_available() is False")


def _load_outputs(view: FrameView, specs) -> tuple[list[str], list[str], torch.Tensor]:
    """(output names, kinds per output, float32 tensor [rows, C]) of the column specs, in order."""
    names, kinds, cols = [], [], []
    for spec in specs:
        comp, p = COLUMNS.resolve(spec)
        got = eng.load(view, view.frame, spec)
        names += list(got)
        kinds += list(comp.decl["kinds"](p))
        cols += list(got.values())
    if len(set(names)) != len(names):
        raise ValueError(f"output names are not unique: {names}")
    arr = np.empty((view.n, len(cols)), dtype=np.float32)
    for j, c in enumerate(cols):
        arr[:, j] = c
    return names, kinds, torch.from_numpy(arr)


def _fingerprint(store) -> str:
    inputs = eng.base_inputs(store)
    return f"{inputs['__source__']}:{inputs['__layout__']}"


def positions_of(full: SampleIndex, sub: SampleIndex) -> np.ndarray:
    """Positions in `full` of the samples of `sub` (same anchors; both are sorted by anchor)."""
    pos = np.searchsorted(full.anchor, sub.anchor)
    if len(pos) and (pos.max() >= len(full) or not np.array_equal(full.anchor[pos], sub.anchor)):
        raise ValueError("some samples of the sub index are not in the channel's index")
    return pos


class StoreChannel:
    """The DataChannel over the column files of a store."""

    def __init__(self, settings: ChannelSettings, report=print):
        _check_device(settings.device)
        self.settings = settings
        st = open_store(settings.store)
        ix_settings = settings.index_settings()
        self.view = FrameView(st, ix_settings.frame)
        self._index, self.reports = build_samples(st, ix_settings, settings.inputs, settings.targets, 1, report,
                                                  view=self.view)
        self.span = gather_span(ix_settings)
        self.window = ix_settings.window
        inputs, self.kinds, x = _load_outputs(self.view, settings.inputs)
        labels, _, y = _load_outputs(self.view, settings.targets)
        pin = settings.device == "cpu" and torch.cuda.is_available()
        dev = torch.device(settings.device)
        self._x, self._y = x.to(dev), y.to(dev)
        self._price = torch.from_numpy(self.view.column("close")).to(dev)
        if pin:
            self._x, self._y = self._x.pin_memory(), self._y.pin_memory()
        self.labels, self.inputs = tuple(labels), tuple(inputs)
        self._offsets = torch.arange(-self.span + 1, 1, dtype=torch.int64)
        self.state: dict | None = None
        self.spec = ChannelSpec(inputs=self.inputs, window=self.window, label_keys=self.labels,
                                timeframes=(ix_settings.frame,), extra=("entry_price",),
                                normalizer=settings.normalizer["name"], store_fingerprint=_fingerprint(st))

    def index(self) -> SampleIndex:
        return self._index

    def _gather(self, anchors: np.ndarray) -> torch.Tensor:
        """Raw rows anchor-S+1 .. anchor of every anchor: [B, S, C] by one tensor index (no per-sample loop)."""
        rows = torch.from_numpy(np.asarray(anchors, dtype=np.int64)).to(self._x.device)
        return self._x[rows[:, None] + self._offsets.to(rows.device)[None, :]]

    def fit(self, train: SampleIndex) -> dict:
        """Fit the normaliser on a seeded sample (<= fit_samples) of the train anchors; keep and return the state."""
        n = len(train)
        if n == 0:
            raise ValueError("fit: the train index is empty")
        rng = np.random.default_rng(self.settings.seed)
        pick = np.sort(rng.choice(n, size=min(n, self.settings.fit_samples), replace=False))
        state = fit_normalizer(self._gather(train.anchor[pick]), tuple(self.kinds), self.settings.normalizer)
        self.state = state
        return {"normalizer": self.settings.normalizer, "state": state}

    def batch(self, ix, device="cpu") -> Batch:
        ix = np.asarray(ix, dtype=np.int64)
        anchors = self._index.anchor[ix]
        x = apply_normalizer(self._gather(anchors), tuple(self.kinds), self.settings.normalizer, self.state)
        rows = torch.from_numpy(anchors).to(self._y.device)
        y = self._y[rows]
        tensors = {"anchor": anchors, "coin": self._index.coin[ix].astype(np.int64), "time": self._index.time[ix]}
        dev = torch.device(device)
        return Batch(x.to(dev, torch.float32), {k: y[:, j].to(dev) for j, k in enumerate(self.labels)},
                     {k: torch.from_numpy(np.ascontiguousarray(v)).to(dev) for k, v in tensors.items()},
                     {"entry_price": self._price[rows].to(dev)})

    def raw(self, pos: int) -> np.ndarray:
        """The raw (un-normalised) gathered window [S, C] of sample `pos`."""
        return self._gather(self._index.anchor[[pos]])[0].cpu().numpy()


def save_batches(channel: "StoreChannel", index: SampleIndex, path, batch_size: int = 4096) -> Path:
    """Write the batches of `index` (samples of the channel's index, e.g. one role) to `path`: x.npy [N, window, C],
    y.npy [N, K] (columns in spec.label_keys order), anchor / coin / time / entry_price .npy and spec.json (with the
    fitted normaliser state). A StoreChannel is the source; call fit() first when the normaliser has a state."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    spec, n = channel.spec, len(index)
    pos = positions_of(channel.index(), index)
    shapes = {"x": (n, spec.window, len(spec.inputs)), "y": (n, len(spec.label_keys)), "anchor": (n,), "coin": (n,),
              "time": (n,), "entry_price": (n,)}
    dtypes = {"x": np.float32, "y": np.float32, "anchor": np.int64, "coin": np.int64, "time": np.int64,
              "entry_price": np.float64}
    maps = {k: np.lib.format.open_memmap(out / f"{k}.npy", mode="w+", dtype=dtypes[k], shape=shapes[k])
            for k in FILES}
    for s in range(0, n, batch_size):
        b = channel.batch(pos[s:s + batch_size])
        e = s + len(b.x)
        maps["x"][s:e] = b.x.cpu().numpy()
        maps["y"][s:e] = np.stack([b.y[k].cpu().numpy() for k in spec.label_keys], axis=1)
        for k in ("anchor", "coin", "time"):
            maps[k][s:e] = b.meta[k].cpu().numpy()
        maps["entry_price"][s:e] = b.extra["entry_price"].cpu().numpy()
    for m in maps.values():
        m.flush()
    fitted = {"normalizer": channel.settings.normalizer, "state": channel.state or {}}
    meta = {"spec": {f: getattr(spec, f) for f in spec.__dataclass_fields__}, "fit": fitted, "rows": n}
    (out / "spec.json").write_text(json.dumps(meta, indent=1, default=list), encoding="utf-8")
    return out


class SavedChannel:
    """A channel read back from `save_batches` files (the prepared mode): batches are slices of the saved memmaps."""

    def __init__(self, path):
        self.path = Path(path)
        meta = json.loads((self.path / "spec.json").read_text(encoding="utf-8"))
        self.spec = ChannelSpec(**meta["spec"])
        self.fitted = meta["fit"]
        self._m = {k: np.load(self.path / f"{k}.npy", mmap_mode="r") for k in FILES}
        self._index = SampleIndex(self._m["anchor"], self._m["coin"], self._m["time"])

    def index(self) -> SampleIndex:
        return self._index

    def fit(self, train: SampleIndex) -> dict:
        """The state saved with the batches (already fitted on the original train rows)."""
        return self.fitted

    def batch(self, ix, device="cpu") -> Batch:
        ix = np.asarray(ix, dtype=np.int64)
        dev = torch.device(device)

        def t(k):
            return torch.from_numpy(np.ascontiguousarray(self._m[k][ix])).to(dev)
        y = t("y")
        return Batch(t("x"), {k: y[:, j] for j, k in enumerate(self.spec.label_keys)},
                     {k: t(k) for k in ("anchor", "coin", "time")}, {"entry_price": t("entry_price")})


def explain(channel: StoreChannel, anchor: int) -> dict:
    """One sample in full: its raw and normalised windows, targets, entry price, coin and time."""
    ix = channel.index()
    pos = int(np.searchsorted(ix.anchor, anchor))
    if pos >= len(ix) or ix.anchor[pos] != anchor:
        raise KeyError(f"anchor row {anchor} is not a sample of this channel")
    b = channel.batch([pos])
    return {"anchor": int(anchor), "coin": channel.view.coins[int(ix.coin[pos])],
            "time": str(pd.Timestamp(int(ix.time[pos]), unit="ms", tz="UTC")),
            "inputs": list(channel.inputs), "kinds": list(channel.kinds),
            "raw_window": channel.raw(pos), "normalized_window": b.x[0].cpu().numpy(),
            "targets": {k: float(v[0]) for k, v in b.y.items()}, "entry_price": float(b.extra["entry_price"][0])}
