"""Branched training through the workflow (owner 2026-12-06, plan docs/plans/2026-12-06-modular-trainer.md): the
modular preset ``branched`` with ``train.objectives`` "branched" trains on an artifact with path labels, the branch
audit passes (the trunk is reached only by its own objective), and the test table carries the decision logits."""

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.core.config import updated
from nig_timenet_torch.core.label_time import PATH_KEY
from nig_timenet_torch.data_io import npy_dir
from nig_timenet_torch.data_io.loading import LoaderSettings
from nig_timenet_torch.data_io.split_plan import sample_times
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.settings import RunSettings
from tests.contract_doc import DATASET_DIR
from tests.data_io.helpers import write_manifest

K = 5


@pytest.fixture()
def art_path(tmp_path):
    ds = npy_dir.load(DATASET_DIR)
    n = len(ds["last_candles"])
    ds[PATH_KEY] = (np.random.default_rng(0).standard_normal((n, K)) * 0.01).astype("float32")
    ds["path_bars"] = K
    dest = tmp_path / "artifact_path.dataset"
    dest.mkdir()
    npy_dir.save(ds, dest)
    _, _, le = sample_times(ds)
    write_manifest(dest, max_bar_time=(pd.Timestamp(int(le.max()), tz="UTC") - pd.Timedelta(ds["base_tf"])).isoformat())
    return dest


@pytest.mark.slow     # rule E3: trains (like tests/workflow/test_run.py)
@pytest.mark.parametrize("cross_section", [False, True])
def test_branched_training_runs_and_the_trunk_is_reached_only_by_its_objective(art_path, tmp_path, cross_section):
    over = {"train.epochs": 1, "train.batch_size": 64, "train.device": "cpu", "evaluation.battery.enabled": False,
            "model.architecture": "modular", "model.overrides": {"preset": ["branched", "tiny"]},
            "train.objectives": "branched", "train.decision_loss": "payoff+path_direction", "train.grad_clip_norm": 1.0}
    if cross_section:
        over.update({"split.cross_section": True, "train.cross_section_loss": "rank_ic",
                     "train.selection_metric": "val_rank_ic_min_reg"})
    s = updated(RunSettings(run_dir=str(tmp_path / "run"), data=LoaderSettings(name=str(art_path))), over)
    run = steps.build(steps.prepare(s, tmp_path / "out"))
    names = ["trunk_without_direction", *(["payoff_on_raw_move"] if cross_section else []), "epoch_on_another_head"]
    assert run.extra["design_warnings"] == names
    steps.train(run)
    audit = run.trainer.audit_report
    assert {"mean.close", "uncertainty.close", "trunk", "decision"} <= set(audit["objectives"])
    assert [o for o, g in audit["objectives"].items() if g["trunk"] > 0] == ["trunk"]
    row = run.result.history[-1]
    assert np.isfinite(row["train_total_loss"]) and "train_decision_path_direction_share_flat" in row
    table = run.table("test")
    assert {f"y_close_decision_logits_{i}" for i in range(3)} <= set(table.columns)


@pytest.mark.slow     # rule E3: trains
@pytest.mark.parametrize("joins, tower", [(("mean.high", "mean.low", "mean.close"), "mean"),
                                          (("decision",), "decision")])
def test_trunk_joins_train_the_trunk_with_the_joined_objectives_and_the_audit_passes(art_path, tmp_path, joins, tower):
    """H23 (round 7): with the joined towers' trunk_grad 1, the merged "trunk" objective is the only one that reaches
    the trunk, and it reaches the joined towers too; every other branch stays isolated (the audit raises otherwise)."""
    over = {"train.epochs": 1, "train.batch_size": 64, "train.device": "cpu", "evaluation.battery.enabled": False,
            "model.architecture": "modular",
            "model.overrides": {"preset": ["branched", "tiny"], "overrides": {f"towers.{tower}.trunk_grad": 1.0}},
            "train.objectives": "branched", "train.decision_loss": "payoff", "train.grad_clip_norm": 1.0,
            "train.trunk_joins": joins, "split.cross_section": True, "train.cross_section_loss": "rank_ic",
            "train.selection_metric": "val_rank_ic_min_reg"}
    s = updated(RunSettings(run_dir=str(tmp_path / "run"), data=LoaderSettings(name=str(art_path))), over)
    run = steps.build(steps.prepare(s, tmp_path / "out"))
    steps.train(run)
    audit = run.trainer.audit_report["objectives"]
    assert not set(joins) & set(audit)
    assert [o for o, g in audit.items() if g["trunk"] > 0] == ["trunk"]
    first = "towers.decision" if tower == "decision" else "towers.mean.close"
    assert audit["trunk"][first] > 0


@pytest.mark.slow     # rule E3: trains
def test_close_heads_train_on_the_five_bar_relative_label(art_path, tmp_path):
    """H24 (round 8): target_options path_bar 5 reaches the close mean / rank / evidence terms and trains."""
    over = {"train.epochs": 1, "train.batch_size": 64, "train.device": "cpu", "evaluation.battery.enabled": False,
            "model.architecture": "modular", "model.overrides": {"preset": ["branched", "tiny"]},
            "train.objectives": "branched", "train.decision_loss": "payoff", "train.grad_clip_norm": 1.0,
            "train.target_options": {"close": {"relative": True, "path_bar": 5}}, "split.cross_section": True,
            "train.cross_section_loss": "rank_ic", "train.selection_metric": "val_rank_ic_min_reg"}
    s = updated(RunSettings(run_dir=str(tmp_path / "run"), data=LoaderSettings(name=str(art_path))), over)
    run = steps.build(steps.prepare(s, tmp_path / "out"))
    steps.train(run)
    terms = {o.name: o for o in run.trainer.objectives}["mean.close"].terms
    assert all(t.options["path_bar"] == 5 for t in terms)
    assert np.isfinite(run.result.history[-1]["train_total_loss"])
