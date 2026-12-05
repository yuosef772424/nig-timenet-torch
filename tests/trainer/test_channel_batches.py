"""P8a: the trainer reads its batches from a DataChannel; same losses as the tensor path, bit for bit on the CPU."""

import dataclasses

import numpy as np
import pytest
import torch
from torch import nn

from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.channel import ChannelSettings, StoreChannel
from nig_timenet_torch.data.store.settings import StoreSettings
from nig_timenet_torch.data_io import npy_dir
from nig_timenet_torch.trainer.channel_batches import ChannelX, channel_rows
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from nig_timenet_torch.workflow.channel_fit import fit_on_channel
from nig_timenet_torch.workflow.flat_run import flat_inputs
from nig_timenet_torch.workflow.tensor_channel import TensorChannel
from tests.contract_doc import DATASET_DIR
from tests.trainer.helpers import LIN_CFG, make_trainer, state_equal

N_TRAIN, N_VAL = 96, 48
SETTINGS = FitSettings(epochs=3, batch_size=32, early_stop=EarlyStopSettings(restore_best_weights=False))


@pytest.fixture(scope="module")
def ds():
    return npy_dir.load(DATASET_DIR)


@pytest.fixture(scope="module")
def channel(ds):
    roles = {"train": np.arange(N_TRAIN), "val": np.arange(N_TRAIN, N_TRAIN + N_VAL)}
    return TensorChannel(ds, roles)


def test_channel_x_behaves_like_the_tensor(ds, channel):
    ix = channel.index()
    x, y = channel_rows(channel, ix.roles["val"])
    ref, ref_y = flat_inputs(ds, ix.anchor[ix.roles["val"]])
    assert isinstance(x, ChannelX) and len(x) == N_VAL and x.shape == tuple(ref.shape)
    assert torch.equal(x[torch.tensor([3, 1, 40])], ref[[3, 1, 40]]) and torch.equal(x[5:9], ref[5:9])
    assert all(torch.equal(a, b) for a, b in zip(x.split(20), ref.split(20), strict=True))
    assert set(y) == set(ref_y) and all(torch.equal(y[k], ref_y[k]) for k in y)
    renamed = channel_rows(channel, ix.roles["val"], {"r": "y_close_reg"})[1]
    assert list(renamed) == ["r"] and torch.equal(renamed["r"], ref_y["y_close_reg"])
    with pytest.raises(KeyError, match="label_map"):
        channel_rows(channel, ix.roles["val"], {"r": "nope"})


def test_tensor_path_and_channel_path_give_bit_equal_losses(ds, channel):
    ix = channel.index()
    rows = {r: ix.anchor[ix.roles[r]] for r in ("train", "val")}
    x_tr, y_tr = flat_inputs(ds, rows["train"])
    x_va, y_va = flat_inputs(ds, rows["val"])
    a = make_trainer()
    res_a = a.fit(x_tr, y_tr, x_va, y_va, SETTINGS)
    b = make_trainer()
    res_b = b.fit(*channel_rows(channel, ix.roles["train"]), *channel_rows(channel, ix.roles["val"]), SETTINGS)
    assert res_a.history == res_b.history and len(res_a.history) == 3     # exact float equality, every log
    assert state_equal(a.model, b.model)
    # evaluate on the channel rows equals the tensor evaluate
    assert a.evaluate(x_va, y_va, 20) == a.evaluate(*channel_rows(channel, ix.roles["val"]), 20)


def test_other_fit_features_work_through_the_channel(ds, channel):
    ix = channel.index()
    xy = channel_rows(channel, ix.roles["train"])
    s = dataclasses.replace(SETTINGS, epochs=1, trace=True, grad_clip_norm=1.0)
    res = make_trainer().fit(*xy, *channel_rows(channel, ix.roles["val"]), s)
    assert "trace_epoch_seconds" in res.history[0]


class MeanLinear(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.fc = nn.Linear(c, 1)

    def forward(self, x):
        return {"pred": self.fc(x.mean(dim=1)).squeeze(-1)}


def test_one_epoch_from_a_store_channel_is_finite(tmp_path):
    build_store(StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"),
                              out=str(tmp_path / "s"), workers=1))
    roles = {"train": {"start": "2025-01-01", "end": "2025-01-12"}, "val": {"start": "2025-01-12",
                                                                           "end": "2025-02-01"}}
    ch = StoreChannel(ChannelSettings.from_dict({
        "store": str(tmp_path / "s"), "index": {"window": 8, "horizon": 3, "frame": "1h", "roles": roles},
        "inputs": [{"name": "log_moves"}, {"name": "log_volume"}],
        "targets": [{"name": "close_return", "params": {"horizon": 3}}]}), report=lambda s: None)
    t = Trainer(MeanLinear(len(ch.spec.inputs)), LIN_CFG, optimizer=lambda ps: torch.optim.SGD(ps, lr=0.05))
    res = fit_on_channel(t, ch, dataclasses.replace(SETTINGS, epochs=1), {"y": "close_return"})
    assert ch.state == {}
    row = res.history[0]
    assert np.isfinite(row["train_total_loss"]) and np.isfinite(row["val_total_loss"])


def test_group_channel_style_indexing_is_refused(channel):
    x, _ = channel_rows(channel, channel.index().roles["val"])
    with pytest.raises(TypeError, match="rows only"):
        x[:, 0, -1]
