"""Store reader

PURPOSE: open_store(path) -> RawStore: read-only access to a built raw bar store; a coin's bars are memmap slices
    of the base frame, or the frame converter's output when another frame is asked; QC masks per coin.
TAGS: store reader, RawStore, memmap, bars, frame, qc mask, manifest
PITFALLS: bars() of the base frame returns read-only VIEWS of the memmaps (copy before changing); a larger frame is
    made by data.store.frames (imported lazily) from ALL raw columns of the coin, then the asked columns are picked;
    unknown coin / column / check names raise KeyError listing the known ones.
"""

import json
from pathlib import Path

import numpy as np

__all__ = ["RawStore", "open_store"]


class RawStore:
    """An opened store folder: ``coins``, ``columns``, ``base_frame``, ``manifest``, ``bars``, ``qc``."""

    def __init__(self, path):
        self.path = Path(path)
        mf = self.path / "manifest.json"
        if not mf.is_file():
            raise FileNotFoundError(f"{self.path} has no manifest.json: not a (complete) store")
        self.manifest = json.loads(mf.read_text(encoding="utf-8"))
        self.base_frame: str = self.manifest["base_frame"]
        self.base_ms: int = int(self.manifest["base_ms"])
        self.columns: tuple[str, ...] = tuple(self.manifest["columns"])
        info = json.loads((self.path / "coins.json").read_text(encoding="utf-8"))
        self._info = {c["name"]: c for c in info}
        self.coins: tuple[str, ...] = tuple(c["name"] for c in info)
        self._maps: dict = {}

    def info(self, name: str) -> dict:
        if name not in self._info:
            raise KeyError(f"unknown coin {name!r}; the store has {len(self.coins)} coins, e.g. {list(self.coins[:5])}")
        return self._info[name]

    def _map(self, kind: str, col: str) -> np.ndarray:
        key = (kind, col)
        if key not in self._maps:
            path = (self.path / "raw" / self.base_frame / f"{col}.npy" if kind == "raw"
                    else self.path / "qc" / f"{col}.npy")
            if not path.is_file():
                known = list(self.columns) if kind == "raw" else sorted(self.manifest["qc"])
                raise KeyError(f"unknown {'column' if kind == 'raw' else 'qc check'} {col!r}; known: {known}")
            self._maps[key] = np.load(path, mmap_mode="r")
        return self._maps[key]

    def bars(self, name: str, columns=None, frame: str | None = None) -> dict:
        """``{column: array}`` of one coin (all columns by default); `frame` other than the base is resampled."""
        i = self.info(name)
        cols = tuple(columns) if columns is not None else self.columns
        if frame is None or frame == self.base_frame:
            return {c: self._map("raw", c)[i["start"]:i["end"]] for c in cols}
        from nig_timenet_torch.data.store import frames  # lazy: only a non-base frame needs the converter
        full = {c: self._map("raw", c)[i["start"]:i["end"]] for c in self.columns}
        res = frames.resample(full, self.base_ms, frame)
        unknown = [c for c in cols if c not in res]
        if unknown:
            raise KeyError(f"unknown column(s) {unknown}; known: {list(res)}")
        return {c: res[c] for c in cols}

    def qc(self, name: str, check: str) -> np.ndarray:
        """The coin's boolean mask of one QC check (True = suspect bar), a read-only view."""
        i = self.info(name)
        return self._map("qc", check)[i["start"]:i["end"]]


def open_store(path) -> RawStore:
    """Open the store folder written by ``build_store``."""
    return RawStore(path)
