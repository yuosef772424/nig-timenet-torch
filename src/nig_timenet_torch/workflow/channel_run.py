"""channel_run: a Run whose inputs and labels come from a DataChannel (the artifact tensors are not built).

PURPOSE:  `prepare_from_channel(settings, channel, art=None, ...)` -> a Run whose `x[stage]` is a ChannelX and
          `y[stage]` the mapped labels, so build / train / train_staged work on it; `store_label_map`, `evaluate_stage`.
TAGS:     channel run, prepare from channel, label map, store label map, run inputs, group ids, timestamp channel, P8
PITFALLS: the roles "train" and "val" (and "test" when present) of channel.index() are the stages; the channel's
          normaliser is fitted on the TRAIN role here, before any batch; with `art` (the artifact whose rows the channel
          serves, e.g. a TensorChannel) the artifact steps (tables, health, test report, battery) work as before;
          WITHOUT `art` the run has no dataset: prepare / build / train / evaluate_stage work, the artifact-based
          evaluation steps do not (they read last_candles, the codec and the asset index: a later step). The timestamp
          channel of a cross-section run is built by ChannelX from the index time (rank), rows are ordered time-major;
          readers that need the time of a row use `run.times_of(stage)`; store label_map: reg = the excursion value,
          class = 1 where it is > 0 (the head's "up" label), so a store run needs the `excursions` target.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.data_io.loading import LoadedData
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.trainer.channel_batches import channel_rows
from nig_timenet_torch.workflow import flat_run, run_common
from nig_timenet_torch.workflow.run_state import Run
from nig_timenet_torch.workflow.settings import RunSettings

__all__ = ["prepare_from_channel", "store_label_map", "evaluate_stage", "STORE_EXCURSION_OF"]

#: price target -> the `excursions` output that is its label (high = best up move, low = worst down move, close = end)
STORE_EXCURSION_OF = {"high": "up", "low": "down", "close": "close"}
STAGES = ("train", "val", "test")


def store_label_map(targets=TARGET_COLUMNS) -> dict[str, str]:
    """{head label key: store output} of the flat heads: `y_<t>_reg` = the excursion, `y_<t>_class` = it is > 0."""
    out = {}
    for t in targets:
        reg, cls = (head_spec(k, t).label_key for k in flat_run.HEAD_KINDS)
        out[reg], out[cls] = STORE_EXCURSION_OF[t], f"{STORE_EXCURSION_OF[t]}:positive"
    return out


def _stand_in(channel) -> LoadedData:
    """What `run_identity` needs of an artifact when a run has none: a data fingerprint (the channel spec's)."""
    return LoadedData(dataset={}, path=Path("channel"), format="channel",
                      manifest=SimpleNamespace(data_fingerprint=channel.spec.fingerprint()))


def _positions(index, grouped: bool) -> dict[str, np.ndarray]:
    """Role positions of the stages; a cross-section run needs the rows time-major (then by coin)."""
    out = {}
    for stage in STAGES:
        pos = np.asarray(index.roles.get(stage, np.zeros(0, dtype=np.int64)), dtype=np.int64)
        out[stage] = pos[np.lexsort((index.coin[pos], index.time[pos]))] if grouped else pos
    return out


def prepare_from_channel(settings: RunSettings, channel, art: LoadedData | None = None,
                         label_map: dict | None = None, out=None, targets: tuple | None = None) -> Run:
    """A Run over the roles of `channel` (see the card). `label_map` {head key: channel label key[:transform]}, None =
    the channel's labels are already the head keys (a TensorChannel)."""
    index = channel.index()
    split = settings.split
    pos = _positions(index, bool(split.cross_section))
    channel.fit(index.role("train"))

    def inputs_of(stage: str):
        return channel_rows(channel, pos[stage], label_map, time_channel=bool(split.cross_section),
                            coin_channel=bool(split.coin_channel))

    def times_of(stage: str) -> torch.Tensor:
        return torch.as_tensor(np.searchsorted(np.unique(index.time), index.time[pos[stage]]), dtype=torch.int64)

    targets = tuple(targets or (run_common.price_targets(art.dataset) if art is not None else TARGET_COLUMNS))
    bounds = run_common.make_plan(art.dataset, split)[1] if art is not None else (None, None)
    idx = {stage: index.anchor[p] for stage, p in pos.items()}
    if out is not None:
        Path(out).mkdir(parents=True, exist_ok=True)
    run = Run(settings, art or _stand_in(channel), targets, idx, bounds, run_common.pick_device(settings),
              None if out is None else Path(out), inputs_of=inputs_of, times_of=times_of)
    for stage in ("train", "val"):
        run.x[stage], run.y[stage] = run.inputs_of(stage)
    return run


@torch.no_grad()
def evaluate_stage(run: Run, stage: str) -> dict[str, float]:
    """The trainer's eval-mode losses and selection metric over ALL rows of `stage` (inputs read on first use)."""
    if stage not in run.x:
        run.x[stage], run.y[stage] = run.inputs_of(stage)
    return run.trainer.evaluate(run.x[stage], run.y[stage], run.fit_settings.batch_size)
