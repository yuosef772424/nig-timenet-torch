"""y['path_close'] reaches the trainer: row-aligned with every other label in train / val / test, through the plain
and the cross-section (panel) split, and a run with it trains. Without path labels the label dict is what it was."""

import numpy as np
import pandas as pd
import pytest
import torch

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.core.label_time import PATH_KEY
from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data_io import npy_dir
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.data_io.split_plan import sample_times
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.settings import RunSettings
from tests.contract_doc import DATASET_DIR
from tests.data_io.helpers import art, write_manifest  # noqa: F401  (fixture)

K = 3


def settings(art_dir, tmp_path, **over):
    base = RunSettings(run_dir=str(tmp_path / "run"), data=LoaderSettings(name=str(art_dir)))
    return updated(base, {"train.epochs": 1, "train.batch_size": 64, "train.device": "cpu", **over})


@pytest.fixture()
def art_path(tmp_path):
    """The fixture artifact with a path_close array whose row i is i + 0.1 * (k + 1): a row's value names the row."""
    ds = npy_dir.load(DATASET_DIR)
    n = len(ds["last_candles"])
    ds[PATH_KEY] = (np.arange(n)[:, None] + 0.1 * np.arange(1, K + 1)[None, :]).astype("float32")
    ds["path_bars"] = K
    dest = tmp_path / "artifact_path.dataset"
    dest.mkdir()
    npy_dir.save(ds, dest)
    write_manifest(dest, max_bar_time=_max_bar_time(ds))
    return dest


def _max_bar_time(ds):
    _, _, le = sample_times(ds)
    return (pd.Timestamp(int(le.max()), tz="UTC") - pd.Timedelta(ds["base_tf"])).isoformat()


def test_without_path_labels_the_label_dict_is_unchanged(art, tmp_path):  # noqa: F811
    run = steps.prepare(settings(art, tmp_path), None)
    assert PATH_KEY not in run.dataset
    assert all(PATH_KEY not in y for y in run.y.values())


@pytest.mark.parametrize("cross_section", [False, True])
def test_path_close_is_row_aligned_in_train_val_test(art_path, tmp_path, cross_section):
    run = steps.prepare(settings(art_path, tmp_path, **{"split.cross_section": cross_section}), None)
    s = run.settings.split
    run.x["test"], run.y["test"] = flat_run.flat_inputs(run.dataset, run.idx["test"], s.cross_section)   # as Run.table
    for stage in ("train", "val", "test"):
        y, idx = run.y[stage], run.idx[stage]
        assert len(idx) and PATH_KEY in y and y[PATH_KEY].shape == (len(idx), K)
        assert y[PATH_KEY].dtype == torch.float32
        np.testing.assert_allclose(y[PATH_KEY][:, 0].numpy(), idx + 0.1)          # the row it belongs to
        # the same rows as the other labels and the timestamps of the split
        np.testing.assert_array_equal(y["y_close_reg"].numpy(), np.asarray(run.dataset["y_close_reg"])[idx])
        assert len(y[PATH_KEY]) == len(y["y_close_reg"]) == len(run.x[stage])
    if cross_section:
        t = np.asarray(run.dataset["last_candles"])[run.idx["train"], TS_COL]
        assert (np.diff(t) >= 0).all()


def test_the_split_purges_by_the_path_label_end(art_path, art, tmp_path):  # noqa: F811
    with_path = steps.prepare(settings(art_path, tmp_path), None)
    plain = steps.prepare(settings(art, tmp_path), None)
    _, _, le_path = sample_times(with_path.dataset)
    _, _, le_plain = sample_times(plain.dataset)
    assert (le_path >= le_plain).all() and (le_path > le_plain).any()
    assert set(with_path.idx["train"]) <= set(plain.idx["train"])
    assert (le_path[with_path.idx["train"]] <= le_path[with_path.idx["train"]].max()).all()


@pytest.mark.slow     # rule E3: trains a step (like tests/workflow/test_run.py)
def test_a_run_with_path_labels_trains(art_path, tmp_path):
    over = {"evaluation.battery.enabled": False}
    run = steps.build(steps.prepare(settings(art_path, tmp_path, **over), tmp_path / "o"))
    steps.train(run)
    assert PATH_KEY in run.y["train"] and run.result is not None
