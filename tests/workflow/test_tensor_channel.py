"""workflow/tensor_channel.py on the tiny artifact: conformance, bit-equality with flat_inputs, roles, shards."""

import numpy as np
import pytest
import torch

from nig_timenet_torch.core.data_channel import DataChannel, check_channel
from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data_io import npy_dir
from nig_timenet_torch.data_io.asset_index import asset_ids
from nig_timenet_torch.workflow.flat_run import flat_inputs
from nig_timenet_torch.workflow.tensor_channel import TensorChannel
from tests.contract_doc import DATASET_DIR


@pytest.fixture(scope="module")
def ds():
    return npy_dir.load(DATASET_DIR)


@pytest.fixture(scope="module")
def roles(ds):
    n = len(ds["X_1h"])
    return {"train": np.arange(0, n * 6 // 10), "val": np.arange(n * 6 // 10, n * 8 // 10),
            "test": np.arange(n * 8 // 10, n)}


def test_conforms(ds, roles):
    ch = TensorChannel(ds, roles)
    assert isinstance(ch, DataChannel) and check_channel(ch) == []
    assert ch.spec.inputs == tuple(ds["feature_order"]) and ch.spec.window == ds["X_1h"].shape[1]
    assert ch.spec.normalizer == "artifact" and ch.fit(ch.index()) == {}


def test_batch_equals_flat_inputs_bit_for_bit(ds, roles):
    ch = TensorChannel(ds, roles)
    ix = np.array([5, 0, 17, 300])
    rows = ch.index().anchor[ix]
    x, y = flat_inputs(ds, rows)
    b = ch.batch(ix)
    assert torch.equal(b.x, x) and list(b.y) == list(y) == list(ch.spec.label_keys)
    assert all(torch.equal(b.y[k], y[k]) for k in y)
    assert np.array_equal(b.meta["anchor"].numpy(), rows)
    assert np.array_equal(b.meta["coin"].numpy(), asset_ids(ds, rows))
    assert np.array_equal(b.meta["time"].numpy(), np.asarray(ds["last_candles"])[rows, TS_COL].astype(np.int64))


def test_roles_map_to_the_right_rows_and_union_is_sorted(ds, roles):
    ch = TensorChannel(ds, {"b": roles["val"], "a": roles["train"], "dup": roles["val"][:3]})
    ix = ch.index()
    assert np.array_equal(ix.anchor, np.sort(ix.anchor)) and len(ix) == len(roles["train"]) + len(roles["val"])
    for name, rows in (("a", roles["train"]), ("b", roles["val"]), ("dup", roles["val"][:3])):
        assert np.array_equal(ix.role(name).anchor, rows)


def test_shards_of_its_index_work(ds, roles):
    ix = TensorChannel(ds, roles).index()
    for by in ("phase", "coin", "time"):
        parts = ix.shard(2, by)
        assert sorted(np.concatenate([p.anchor for p in parts])) == sorted(ix.anchor)


def test_two_timeframes_name_channels_per_frame(ds, roles):
    two = dict(ds)
    two["X_4h"] = ds["X_1h"]
    two["timeframes"] = ["1h", "4h"]
    ch = TensorChannel(two, roles, timeframes=("1h", "4h"))
    f = len(ds["feature_order"])
    assert len(ch.spec.inputs) == 2 * f and ch.spec.inputs[0].startswith("1h:") and ch.spec.inputs[f].startswith("4h:")
    assert check_channel(ch) == []
