"""P8b: a Run built from a DataChannel gives the same training and test report as the artifact run (TensorChannel),
and a run over a StoreChannel prepares, builds, trains and evaluates."""

import numpy as np
import torch

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.data.store.build import build_store
from nig_timenet_torch.data.store.channel import ChannelSettings, StoreChannel
from nig_timenet_torch.data.store.settings import StoreSettings
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.trainer.channel_batches import ChannelX, fit_inputs
from nig_timenet_torch.trainer.groups import row_groups
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.channel_run import evaluate_stage, prepare_from_channel, store_label_map
from nig_timenet_torch.workflow.settings import RunSettings
from nig_timenet_torch.workflow.tensor_channel import TensorChannel
from tests.data_io.helpers import art  # noqa: F401  (fixture)


def cfg(tmp_path, name, art_dir=None, **over):
    base = RunSettings(run_dir=str(tmp_path / name), data=LoaderSettings(name=str(art_dir) if art_dir else "unused"))
    return updated(base, {"train.epochs": 2, "train.batch_size": 32, "train.device": "cpu", "split.max_rows": 60,
                          "evaluation.health_max_rows": 30, **over})


def timeless(history):
    """The history without the wall-clock columns."""
    return [{k: v for k, v in h.items() if "seconds" not in k} for h in history]


def channel_over(run):
    return TensorChannel(run.dataset, {k: v for k, v in run.idx.items()})


def test_channel_run_equals_the_artifact_run_bit_for_bit(art, tmp_path):  # noqa: F811
    a = steps.build(steps.prepare(cfg(tmp_path, "a", art), tmp_path / "oa"))
    steps.train(a)
    rep_a = steps.test_step(a)
    b = prepare_from_channel(cfg(tmp_path, "b", art), channel_over(a), art=a.art, out=tmp_path / "ob")
    assert isinstance(b.x["train"], ChannelX) and all(np.array_equal(a.idx[k], b.idx[k]) for k in a.idx)
    steps.build(b)
    steps.train(b)
    assert timeless(a.result.history) == timeless(b.result.history) and len(a.result.history) == 2
    sa, sb = a.trainer.model.state_dict(), b.trainer.model.state_dict()
    assert sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)
    rep_b = steps.test_step(b)           # the test inputs are read from the channel on first use
    assert rep_a == rep_b and evaluate_stage(a, "val") == evaluate_stage(b, "val")
    assert steps.health_step(b) is b


def test_group_ids_and_timestamp_channel_of_a_channel_run(art, tmp_path):  # noqa: F811
    s = cfg(tmp_path, "g", art, **{"split.cross_section": True})
    ref = steps.prepare(s)
    ch = channel_over(ref)
    run = prepare_from_channel(s, ch, art=ref.art)
    x_ref = ref.x["train"]
    assert run.x["train"].shape == tuple(x_ref.shape) and run.x["train"].shape[2] == x_ref.shape[2]
    g_run, g_ref = row_groups(run.x["train"]), row_groups(x_ref)
    assert np.array_equal(g_run[:, None] == g_run[None, :], g_ref[:, None] == g_ref[None, :])   # same timestamps
    assert torch.equal(row_groups(run.x["train"][:20]), g_run[:20])
    assert fit_inputs(run.x["train"], True).shape[2] == x_ref.shape[2] - 1
    assert torch.equal(fit_inputs(x_ref, False), x_ref)             # a tensor is used whole
    assert np.array_equal(flat_run.time_ids(ref.dataset, ref.idx["val"]) == flat_run.time_ids(
        ref.dataset, ref.idx["val"])[:1], run.times_of("val").numpy() == run.times_of("val").numpy()[:1])


def test_store_channel_run_prepares_builds_trains_and_evaluates(tmp_path):
    build_store(StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"),
                              out=str(tmp_path / "s"), workers=1))
    roles = {"train": {"start": "2025-01-01", "end": "2025-01-12"}, "val": {"start": "2025-01-12",
                                                                           "end": "2025-01-16"},
             "test": {"start": "2025-01-16", "end": "2025-02-01"}}
    ch = StoreChannel(ChannelSettings.from_dict({
        "store": str(tmp_path / "s"), "index": {"window": 16, "horizon": 3, "frame": "1h", "roles": roles},
        "inputs": [{"name": "log_moves"}, {"name": "log_volume"}],
        "targets": [{"name": "excursions", "params": {"horizon": 3}}]}), report=lambda s: None)
    run = prepare_from_channel(cfg(tmp_path, "st", **{"train.epochs": 1}), ch, label_map=store_label_map())
    assert set(run.y["train"]) == set(store_label_map()) and set(run.y["train"]["y_close_class"].unique().tolist()) <= {
        0.0, 1.0}
    steps.build(run)
    steps.train(run)
    row = run.result.history[0]
    assert np.isfinite(row["train_total_loss"]) and np.isfinite(row["val_total_loss"])
    metrics = evaluate_stage(run, "test")
    assert all(np.isfinite(v) for v in metrics.values() if isinstance(v, float))
    assert len(run.x["test"]) == len(run.idx["test"]) > 0


def test_cross_section_store_run_trains(tmp_path):
    build_store(StoreSettings(source={"name": "synthetic", "params": {"days": 20}}, coins=("P1USDT", "P2USDT"),
                              out=str(tmp_path / "s"), workers=1))
    roles = {"train": {"start": "2025-01-01", "end": "2025-01-12"}, "val": {"start": "2025-01-12",
                                                                           "end": "2025-01-16"}}
    ch = StoreChannel(ChannelSettings.from_dict({
        "store": str(tmp_path / "s"), "index": {"window": 16, "horizon": 3, "frame": "1h", "roles": roles},
        "inputs": [{"name": "log_moves"}, {"name": "log_volume"}],
        "targets": [{"name": "excursions", "params": {"horizon": 3}}]}), report=lambda s: None)
    run = prepare_from_channel(cfg(tmp_path, "cs", **{"train.epochs": 1, "split.cross_section": True}), ch,
                               label_map=store_label_map())
    t = ch.index().time[ch.index().roles["train"]]
    assert (np.diff(run.x["train"].channel.index().time[run.x["train"].positions]) >= 0).all() and len(t)
    steps.build(run)
    steps.train(run)
    assert np.isfinite(run.result.history[0]["train_total_loss"])
