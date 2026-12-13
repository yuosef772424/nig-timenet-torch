"""FrameView: every coin of a store in one frame, laid out contiguously; its row number is a sample's anchor.

PURPOSE:  `FrameView(store, frame)`: every coin's bars of `frame` in store order (`span`, `ts`, `close_ts`, `coin`,
          `column`, `bars`) and the frame's QC masks (a frame bar is suspect when any of its base bars is).
TAGS:     frame view, rows, anchor, layout, frame converter, qc mask, close time, store, P3, P4
PITFALLS: built on open from the raw store (no cache): deterministic, so a column file written for this layout stays
          valid while the store does not change; a coin with no full bar of the frame has an empty span; columns of
          the layout are float64 copies (whole store in RAM per asked column: the channel loads only what it needs).
"""

import numpy as np

from nig_timenet_torch.data.store import frames
from nig_timenet_torch.data.store.reader import RawStore

__all__ = ["FrameView"]


class FrameView:
    """Rows of one frame over all coins of a store."""

    def __init__(self, store: RawStore, frame: str | None = None):
        self.store = store
        self.frame = frame or store.base_frame
        self.frame_ms = frames.frame_ms(self.frame)
        self.coins = store.coins
        self._bars = {n: store.bars(n, frame=self.frame) for n in self.coins}
        lens = np.array([len(self._bars[n]["ts"]) for n in self.coins], dtype=np.int64)
        ends = np.cumsum(lens)
        self._span = {n: (int(e - k), int(e)) for n, k, e in zip(self.coins, lens, ends, strict=True)}
        self.n = int(ends[-1]) if len(ends) else 0
        self.ts = self.column("ts").astype(np.int64)
        self.close_ts = self.ts + self.frame_ms
        self.coin = np.repeat(np.arange(len(self.coins), dtype=np.int64), lens)

    def span(self, name: str) -> tuple[int, int]:
        return self._span[name]

    def bars(self, name: str) -> dict:
        """One coin's raw columns in this frame."""
        return self._bars[name]

    def column(self, col: str) -> np.ndarray:
        """A raw column over every row of the layout (float64; `ts` as stored)."""
        parts = [np.asarray(self._bars[n][col]) for n in self.coins]
        return np.concatenate(parts) if parts else np.zeros(0)

    def qc(self, check: str) -> np.ndarray:
        """True where the frame bar holds at least one base bar marked by `check`."""
        out = []
        for n in self.coins:
            mask = np.asarray(self.store.qc(n, check), dtype=bool)
            if self.frame == self.store.base_frame:
                out.append(mask)
                continue
            on, starts, full, _ = frames.full_buckets(self.store.bars(n, columns=("ts",))["ts"], self.store.base_ms,
                                                      self.frame)
            m = mask[on]
            out.append(np.logical_or.reduceat(m, starts)[full] if len(m) else np.zeros(0, dtype=bool))
        return np.concatenate(out) if out else np.zeros(0, dtype=bool)
