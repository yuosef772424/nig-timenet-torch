"""channel_batches: the trainer's (x, y) of one role read from a DataChannel instead of one big CPU tensor.

PURPOSE:  `channel_rows(channel, positions, label_map, chunk, device) -> (ChannelX, y)`: a lazy x gathering each
          batch from the channel, and a dict of label tensors; both go to `Trainer.fit` in place of tensors (P8a).
TAGS:     channel batches, data channel, trainer, lazy x, batch source, label map, tensor path, migration, P8
PITFALLS: `positions` index channel.index() (e.g. `index().roles["train"]`); the order of rows is the order of
          `positions`, so the trainer's seeded shuffle picks the same samples as on a tensor; y is read ONCE at the
          start by chunked channel.batch calls (their x is thrown away: a label costs one extra pass over the role),
          y values are float32 on the CPU; a batch is gathered per call, with no cache (x[ix] once per step); a group
          channel (cross-section, row_groups(x) reads x's last channel) and day weights need the real tensor and
          raise a TypeError here; `label_map` {trainer key: channel label key} renames the labels (default: identity).
"""

from collections.abc import Iterator, Mapping

import numpy as np
import torch

__all__ = ["ChannelX", "channel_rows"]


def _positions(ix, n: int) -> np.ndarray:
    """Row numbers of a trainer index (slice, int array, LongTensor, list) among the n rows."""
    if isinstance(ix, tuple):
        raise TypeError("ChannelX is indexed by rows only (a group channel / row_groups(x) and day weights need the "
                        "real tensor: build it with flat_inputs)")
    if isinstance(ix, slice):
        return np.arange(n)[ix]
    if isinstance(ix, torch.Tensor):
        ix = ix.cpu().numpy()
    return np.atleast_1d(np.asarray(ix, dtype=np.int64))


class ChannelX:
    """Lazy x of one role: every read of rows goes to ``channel.batch`` (nothing is held in memory)."""

    def __init__(self, channel, positions: np.ndarray, device="cpu"):
        self.channel = channel
        self.positions = np.asarray(positions, dtype=np.int64)
        self.device = device
        spec = channel.spec
        self.shape = (len(self.positions), spec.window, len(spec.inputs))

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, ix) -> torch.Tensor:
        rows = self.positions[_positions(ix, len(self))]
        return self.channel.batch(rows, self.device).x

    def split(self, size: int) -> Iterator[torch.Tensor]:
        """Consecutive chunks of `size` rows, gathered one at a time (the tensor's ``split`` without the tensor)."""
        for s in range(0, len(self), size):
            yield self[slice(s, s + size)]


def _labels(channel, positions: np.ndarray, label_map: Mapping[str, str] | None, chunk: int) -> dict:
    keys = tuple(channel.spec.label_keys)
    wanted = dict(label_map) if label_map is not None else {k: k for k in keys}
    missing = sorted(set(wanted.values()) - set(keys))
    if missing:
        raise KeyError(f"label_map names {missing}, the channel's label keys are {list(keys)}")
    parts = {src: [] for src in wanted.values()}
    for s in range(0, len(positions), chunk):
        b = channel.batch(positions[s:s + chunk], "cpu")
        for src in parts:
            parts[src].append(b.y[src].to(torch.float32))
    empty = torch.zeros(0, dtype=torch.float32)
    return {dst: torch.cat(parts[src]) if parts[src] else empty for dst, src in wanted.items()}


def channel_rows(channel, positions, label_map: Mapping[str, str] | None = None, chunk: int = 4096,
                 device="cpu") -> tuple[ChannelX, dict[str, torch.Tensor]]:
    """(x, y) of the samples at `positions` of `channel.index()`, to hand to ``Trainer.fit`` / ``evaluate``."""
    positions = np.asarray(positions, dtype=np.int64)
    return ChannelX(channel, positions, device), _labels(channel, positions, label_map, chunk)
