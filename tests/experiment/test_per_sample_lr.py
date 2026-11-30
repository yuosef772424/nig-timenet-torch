"""The opt-in per-optimizer-step learning-rate schedule (owner idea: lr = base * (1 - step/total) + floor)."""

import pytest

from nig_timenet_torch.experiment import ExperimentSettings, run_experiment
from nig_timenet_torch.trainer.schedules import PerStepLrSettings, per_step_lr
from tests.experiment.helpers import make_bundle, make_run


def test_the_formula_matches_the_owner_example():
    s = PerStepLrSettings(base_lr=0.005, floor_lr=0.0002, total_steps=4)
    assert [round(per_step_lr(s, step), 10) for step in range(5)] == [0.005, 0.0038, 0.0026, 0.0014, 0.0002]


def test_warmup_and_unknown_curve_are_checked():
    s = PerStepLrSettings(base_lr=0.01, floor_lr=0.0, total_steps=4, warmup_steps=2)
    assert per_step_lr(s, 0) == pytest.approx(0.005)
    assert per_step_lr(s, 1) == pytest.approx(0.01)
    assert per_step_lr(s, 3) == pytest.approx(0.005)
    with pytest.raises(ValueError, match="unknown per-step curve"):
        PerStepLrSettings(base_lr=0.01, curve="nope")
    with pytest.raises(ValueError, match="total_steps"):
        per_step_lr(PerStepLrSettings(base_lr=0.01), 0)


def test_the_trainer_changes_the_lr_every_step_and_logs_both_ends(tmp_path):
    settings = ExperimentSettings(
        run=make_run(tmp_path, epochs=2), data_provider="arrays", data_options={"bundle": make_bundle()},
        trainer="torch",
        trainer_options={"checkpoint": False, "per_sample_lr": {"base_lr": 0.005, "floor_lr": 0.0002,
                                                                "total_steps": 4}})
    result = run_experiment(settings)
    rows = result.training.history
    assert [(round(r["lr"], 10), round(r["lr_end"], 10)) for r in rows] == [
        (0.005, 0.0038), (0.0026, 0.0014)]
    assert result.training.extra["trainer"].optimizer.param_groups[0]["lr"] == pytest.approx(0.0014)


def test_the_default_is_off_and_does_not_add_a_history_key(tmp_path):
    result = run_experiment(ExperimentSettings(run=make_run(tmp_path), data_provider="arrays",
                                               data_options={"bundle": make_bundle()}, trainer="torch",
                                               trainer_options={"checkpoint": False}))
    assert "lr_end" not in result.training.history[0]
