"""channel_batches: the trainer's (x, y) of one role read from a DataChannel instead of one big CPU tensor.

PURPOSE:  `channel_rows(channel, positions, label_map, ...) -> (ChannelX, y)`: a lazy x gathering each batch from the
          channel (optional time / coin channels) and label tensors, for `Trainer.fit`; `fit_inputs` bounds x for scalers.
TAGS:     channel batches, data channel, trainer, lazy x, batch source, label map, tensor path, group ids, P8
PITFALLS: label_map values are "output" or "output:transform" (TRANSFORMS: positive = 1.0 where > 0); the time / coin
          channel ids are ranks over the whole channel index (a group id, not the dataset's time_ids values);
          `positions` index channel.index() and fix the ORDER of rows (the trainer's seeded shuffle then picks the
          same samples as on a tensor; a cross-section run needs them time-major); y is read ONCE by chunked
          channel.batch calls (their x is thrown away); a batch is gathered per call, no cache; ChannelX is indexed by
          rows only (a tuple index raises TypeError: whole-tensor readers use `fit_inputs` or stay on tensors);
          `row_groups(x)` asks `x.row_groups()` when it exists; `fit_inputs` returns a tensor unchanged.
"""

from collections.abc import Iterator, Mapping

import numpy as np
import torch

__all__ = ["ChannelX", "channel_rows", "fit_inputs", "TRANSFORMS", "FIT_ROWS"]

#: rows of x a scaler is fitted on at most when x is a channel (a tensor is used whole)
FIT_ROWS = 100_000
#: label_map "output:transform" -> the function applied to the channel's label
TRANSFORMS = {"": lambda v: v, "positive": lambda v: (v > 0).to(torch.float32)}


def _positions(ix, n: int) -> np.ndarray:
    """Row numbers of a trainer index (slice, int array, LongTensor, list) among the n rows."""
    if isinstance(ix, tuple):
        raise TypeError("ChannelX is indexed by rows only (a whole-tensor reader must use fit_inputs or the real "
                        "tensor: build it with flat_inputs)")
    if isinstance(ix, slice):
        return np.arange(n)[ix]
    if isinstance(ix, torch.Tensor):
        ix = ix.cpu().numpy()
    return np.atleast_1d(np.asarray(ix, dtype=np.int64))


def _ranks(values: np.ndarray, universe: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.unique(universe), values)


class ChannelX:
    """Lazy x of one role: every read of rows goes to ``channel.batch`` (nothing is held in memory). With
    ``time_channel`` / ``coin_channel`` the flat_inputs channels (coin first, then time; ids repeated over the window)
    are appended."""

    def __init__(self, channel, positions: np.ndarray, device="cpu", *, time_channel: bool = False,
                 coin_channel: bool = False):
        self.channel = channel
        self.positions = np.asarray(positions, dtype=np.int64)
        self.device = device
        index = channel.index()
        self._extra = []
        if coin_channel:
            self._extra.append(index.coin.astype(np.float64))
        if time_channel:
            self._extra.append(_ranks(index.time, index.time).astype(np.float64))
        spec = channel.spec
        self.shape = (len(self.positions), spec.window, len(spec.inputs) + len(self._extra))
        self._time = time_channel

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, ix) -> torch.Tensor:
        rows = self.positions[_positions(ix, len(self))]
        x = self.channel.batch(rows, self.device).x
        if not self._extra:
            return x
        ids = [torch.as_tensor(e[rows], dtype=torch.float32, device=x.device)[:, None, None].expand(-1, x.shape[1], 1)
               for e in self._extra]
        return torch.cat([x, *ids], dim=-1)

    def split(self, size: int) -> Iterator[torch.Tensor]:
        """Consecutive chunks of `size` rows, gathered one at a time (the tensor's ``split`` without the tensor)."""
        for s in range(0, len(self), size):
            yield self[slice(s, s + size)]

    def row_groups(self) -> torch.Tensor:
        """The group id (timestamp rank, int64) of every row, without gathering x (needs ``time_channel``)."""
        if not self._time:
            raise ValueError("row_groups needs ChannelX(time_channel=True)")
        return torch.as_tensor(self._extra[-1][self.positions]).round().to(torch.int64)

    def materialize(self, limit: int) -> torch.Tensor:
        """At most `limit` evenly strided rows as one tensor (all of them when there are fewer)."""
        n = len(self)
        step = max(1, -(-n // limit))
        return self[slice(0, n, step)]


def fit_inputs(x, strip_last: bool = False, limit: int = FIT_ROWS) -> torch.Tensor:
    """The x a scaler is fitted on: a tensor as it is, a ChannelX materialised (<= `limit` strided rows); with
    `strip_last` the last channel (the timestamp channel of a cross-section run) is dropped."""
    full = getattr(x, "materialize", None)
    x = x if full is None else full(limit)
    return x[..., :-1] if strip_last else x


def _labels(channel, positions: np.ndarray, label_map: Mapping[str, str] | None, chunk: int) -> dict:
    keys = tuple(channel.spec.label_keys)
    wanted = {k: k for k in keys} if label_map is None else dict(label_map)
    parsed = {dst: tuple(str(src).split(":", 1)) + ("",) for dst, src in wanted.items()}
    parsed = {dst: (p[0], p[1]) for dst, p in parsed.items()}
    missing = sorted({s for s, _ in parsed.values()} - set(keys))
    unknown = sorted({tr for _, tr in parsed.values()} - set(TRANSFORMS))
    if missing or unknown:
        raise KeyError(f"label_map names outputs {missing} (the channel's label keys: {list(keys)}) and transforms "
                       f"{unknown} (known: {list(TRANSFORMS)})")
    parts = {src: [] for src, _ in parsed.values()}
    for s in range(0, len(positions), chunk):
        b = channel.batch(positions[s:s + chunk], "cpu")
        for src in parts:
            parts[src].append(b.y[src].to(torch.float32))
    empty = torch.zeros(0, dtype=torch.float32)
    return {dst: TRANSFORMS[tr](torch.cat(parts[src]) if parts[src] else empty) for dst, (src, tr) in parsed.items()}


def channel_rows(channel, positions, label_map: Mapping[str, str] | None = None, chunk: int = 4096, device="cpu",
                 *, time_channel: bool = False, coin_channel: bool = False) -> tuple[ChannelX, dict[str, torch.Tensor]]:
    """(x, y) of the samples at `positions` of `channel.index()`, to hand to ``Trainer.fit`` / ``evaluate``."""
    positions = np.asarray(positions, dtype=np.int64)
    return (ChannelX(channel, positions, device, time_channel=time_channel, coin_channel=coin_channel),
            _labels(channel, positions, label_map, chunk))
