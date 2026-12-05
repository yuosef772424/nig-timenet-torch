"""TensorChannel: today's materialised artifact (x windows, label arrays) behind the DataChannel contract.

PURPOSE:  Wrap a loaded dataset dict and role -> artifact-row maps as a DataChannel (spec, index, fit, batch), so the
          consumers can move to the contract before the store exists (migration only; StoreChannel replaces it).
TAGS:     tensor channel, data channel, artifact rows, flat inputs, migration, sample index, roles, batch
PITFALLS: anchors are artifact ROW ids and the index is the sorted union of the role rows (a row in two roles is one
          sample); `fit` returns {} because the normalisation lives in the artifact and the model; the time and coin
          channels are OFF (they are meta); spec.inputs follow `feature_order` per frame, `f"{tf}:{name}"` when
          several frames are concatenated.

Plan: docs/plans/2026-12-05-data-pipeline-v2.md sections 6-7 (stage P1).
"""

from collections.abc import Mapping

import numpy as np
import torch

from nig_timenet_torch.core.data_channel import Batch, ChannelSpec, SampleIndex
from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data_io.asset_index import asset_ids
from nig_timenet_torch.workflow.flat_run import flat_inputs
from nig_timenet_torch.workflow.run_common import input_keys

__all__ = ["TensorChannel"]


class TensorChannel:
    """A DataChannel over an artifact dataset; ``roles`` maps a role name to artifact row ids."""

    def __init__(self, dataset: dict, roles: Mapping[str, np.ndarray], timeframes: tuple = ()):
        self.dataset = dataset
        self.timeframes = tuple(timeframes)
        rows = {name: np.asarray(r, dtype=np.int64) for name, r in roles.items()}
        union = np.unique(np.concatenate(list(rows.values()))) if rows else np.zeros(0, dtype=np.int64)
        times = np.asarray(dataset["last_candles"])[union, TS_COL].astype(np.int64)
        self._index = SampleIndex(union, asset_ids(dataset, union), times,
                                  {name: np.searchsorted(union, r) for name, r in rows.items()})
        keys = input_keys(dataset, self.timeframes)
        x, y = flat_inputs(dataset, union[:1], timeframes=self.timeframes)
        order = list(dataset["feature_order"])
        names = ([f"{k[2:]}:{n}" for k in keys for n in order] if len(keys) > 1 else order)
        if len(names) != x.shape[-1]:
            raise ValueError(f"feature_order gives {len(names)} channel names but x has {x.shape[-1]} channels")
        self.spec = ChannelSpec(inputs=tuple(names), window=int(x.shape[1]), label_keys=tuple(y),
                                timeframes=self.timeframes or tuple(dataset["timeframes"]), normalizer="artifact")

    def index(self) -> SampleIndex:
        return self._index

    def fit(self, train: SampleIndex) -> dict:
        return {}

    def batch(self, ix: np.ndarray, device="cpu") -> Batch:
        ix = np.asarray(ix, dtype=np.int64)
        idx = self._index
        x, y = flat_inputs(self.dataset, idx.anchor[ix], timeframes=self.timeframes)
        meta = {"anchor": idx.anchor[ix], "coin": idx.coin[ix], "time": idx.time[ix]}
        return Batch(x.to(device), {k: v.to(device) for k, v in y.items()},
                     {k: torch.as_tensor(v).to(device) for k, v in meta.items()})
