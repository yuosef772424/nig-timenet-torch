"""The modular model (moe4 + difficulty) through the run workflow on a small E5 artifact (CPU): the steps run, the
prediction tables hold its outputs, the run record holds the router stats."""

import json

import numpy as np
import pytest

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.data_io.synthetic_regime import RegimeSyntheticSettings, write_regime_synthetic
from nig_timenet_torch.model.architectures import ModelSettings
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.panel_report import group_reading
from nig_timenet_torch.workflow.run_summary import SUMMARY
from nig_timenet_torch.workflow.settings import RunSettings


@pytest.fixture(scope="module")
def e5_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("e5run")
    art = root / "e5.dataset"
    write_regime_synthetic(art, RegimeSyntheticSettings(n_coins=8, n_bars=600, seed=1), source_commit="0" * 40)
    s = RunSettings(run_dir=str(root / "run"), data=LoaderSettings(name=str(art), local_dir=""))
    s = updated(s, {"train.epochs": 2, "train.batch_size": 64, "train.device": "cpu", "split.cross_section": True,
                    "model": ModelSettings("modular", {"preset": ["tiny", "moe4", "difficulty"]})})
    run = steps.run_all(s, root / "out")
    steps.write_summary(run)
    return run, root / "out"


def test_the_run_finishes_and_the_tables_hold_the_models_outputs(e5_run):
    run, out = e5_run
    assert run.result.epochs_done == 2 and (out / "test_report.json").is_file()
    assert (out / "health_report.json").is_file()
    for stage in ("val", "test"):
        table = run.table(stage)
        assert len(table) == len(run.idx[stage]) > 0
        for key in (*head_spec("nig_regression", "close").output_keys.values(),
                    *head_spec("difficulty", "close").output_keys.values()):
            assert key in table and np.isfinite(table[key]).all(), (stage, key)


def test_the_run_record_holds_the_router_stats(e5_run):
    _, out = e5_run
    rec = json.loads((out / SUMMARY).read_text())
    stats = rec["router_stats"]
    assert len(stats["load"]) == 4 and len(stats["bias"]) == 4 and stats["gate_entropy"] >= 0


def test_group_reading_on_the_trained_run_has_every_regime_and_the_pooled_row(e5_run):
    run, out = e5_run
    rd = group_reading(run.table("test"), run.dataset, run.idx["test"], "oracle_regime_id")
    assert "pooled" in rd and set(rd) <= {"0", "1", "pooled"} and rd["pooled"]["rows"] == len(run.idx["test"])
    assert rd["pooled"]["oracle_rank_ic"] > 0 and np.isfinite(rd["pooled"]["model_rank_ic"])
    assert (out / "battery_report.txt").is_file()
