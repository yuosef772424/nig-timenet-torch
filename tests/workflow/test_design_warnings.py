"""workflow.design_warnings: a faulty design is named where it is on, its repair silences it, the default is quiet."""

import pytest
import torch

from nig_timenet_torch.colab.job import parse_job
from nig_timenet_torch.core.config import updated
from nig_timenet_torch.jobs import rolling
from nig_timenet_torch.model.modular.presets import preset
from nig_timenet_torch.workflow import design_warnings as dw
from nig_timenet_torch.workflow.settings import RunSettings
from tests.contract_doc import ROOT

BRANCHED = {"train.objectives": "branched", "split.cross_section": True}
RELATIVE = {"close": {"relative": True, "risk_scaled": True}}
SCALED = {"relative": "scaled", "risk_scaled": True}


def names(over: dict, *presets: str, window: int = 32) -> set[str]:
    model = preset(*presets) if presets else None
    return {w.name for w in dw.design_warnings(updated(RunSettings(run_dir="r"), over), model, window)}


def test_the_default_run_has_no_warning():
    assert names({}) == set() and names({}, "small") == set()


def test_the_branched_design_is_named_and_the_repaired_one_is_not():
    assert names({**BRANCHED, "train.target_options": RELATIVE}, "branched") == {w.name for w in dw.DESIGN_WARNINGS}
    assert names({**BRANCHED, "train.target_options": {"close": SCALED},
                  "train.selection_metric": "val_rank_ic_close_path"}, "direct") == set()


@pytest.mark.parametrize("name, repair, presets", [
    ("trunk_without_direction", {"train.trunk_joins": ["mean.close"]}, ("branched",)),
    ("market_in_relative_label", {"train.target_options": {"close": SCALED}}, ("branched",)),
    ("payoff_on_raw_move", {"train.decision_options": {"payoff": SCALED}}, ("branched",)),
    ("epoch_on_another_head", {"train.selection_metric": "val_decision_loss"}, ("branched",)),
])
def test_each_warning_goes_with_its_own_repair_only(name, repair, presets):
    faulty = {**BRANCHED, "train.target_options": RELATIVE}
    assert names(faulty, *presets) - names({**faulty, **repair}, *presets) == {name}


def test_the_template_of_a_new_round_uses_none_of_them():
    """A new round copies this job file, so it must not start from a design named here."""
    job = parse_job((ROOT / "docs" / "jobs" / "template-rolling-direct.json").read_text(encoding="utf-8"))
    settings = rolling.run_settings(rolling.CONFIG(**job["config"]), "0" * 40)
    over = job["config"]["model_overrides"]
    model = preset(*over["preset"]).updated(over["overrides"])
    assert model.stem.tail_bars == 32 and settings.train.selection_metric == "val_rank_ic_close_path"
    assert dw.design_warnings(settings, model, 32) == []


def test_a_long_tail_repairs_the_trunk_only_when_it_covers_the_window():
    assert "trunk_without_direction" in names(BRANCHED, "branched", "tail4")
    assert "trunk_without_direction" not in names(BRANCHED, "branched", "tail4", window=4)


def test_report_prints_once_and_returns_the_names_every_time(capsys, monkeypatch):
    monkeypatch.setattr(dw, "_PRINTED", set())
    settings = updated(RunSettings(run_dir="r"), {**BRANCHED})
    model = torch.nn.Linear(1, 1)
    assert dw.report(settings, model, 32) == []                                    # not a modular model
    model.settings = preset("branched")
    first = dw.report(settings, model, 32)
    assert first == dw.report(settings, model, 32) == ["trunk_without_direction", "payoff_on_raw_move",
                                                       "epoch_on_another_head"]
    assert capsys.readouterr().out.count("DESIGN WARNING") == 3


def test_the_evidence_exists():
    assert (ROOT / dw.AUDIT).is_file()
    for w in dw.DESIGN_WARNINGS:
        assert w.evidence.startswith(dw.AUDIT) and w.says and w.instead
