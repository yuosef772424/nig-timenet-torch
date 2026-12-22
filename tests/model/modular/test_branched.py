"""Modular model: towers.split per_target, the decision head, the branched preset, trunk_objective.reads_h."""

import math

import pytest
import torch

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.model.architectures import ModelSettings, build_model
from nig_timenet_torch.model.contract import contract_of
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.presets import preset
from nig_timenet_torch.model.modular.stems import TailInput
from nig_timenet_torch.model.scalers import fit_scalers
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow.settings import RunSettings
from tests.model.modular.helpers import TARGETS, F, T, data, fitted

#: the fixed-seed reference of the shared mode (torch.manual_seed(0), ("tiny",), data(), eval): the double sum of each
#: output, recorded from the model BEFORE the per_target work, so any change of construction order or numbers shows
SHARED_REFERENCE = {
    False: {"y_close": 0.06753621327516157, "y_close_nu": 20.621403753757477, "y_close_beta": 0.008286713331472129,
            "y_high_confidence": 18.72311532497406, "y_low_class_logits": 14.337452441453934,
            "y_low_epistemic": 0.42458514496684074},
    True: {"y_high": 0.42524504009634256, "y_low": -0.28744469303637743, "y_close": 0.06753621327516157},
}


def _target_of(name: str) -> str | None:
    """The target a parameter belongs to: ``towers.<g>.<t>...`` / ``heads.<k>.<t>...`` (None: not a per-target one)."""
    parts = name.split(".")
    return parts[2] if parts[0] in ("towers", "heads") and len(parts) > 2 and parts[2] in TARGETS else None


def _grads(model, loss):
    names, params = zip(*model.named_parameters(), strict=True)
    got = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return {n: (None if g is None else g) for n, g in zip(names, got, strict=True)}


def _live(g):
    return g is not None and bool((g != 0).any())


def _target_loss(out, t):
    skip = ("decision_logits", "difficulty", "ridge")
    return sum(v.sum() for k, v in out.items() if k.startswith(f"y_{t}") and not k.endswith(skip))


@pytest.mark.parametrize("ordered", [False, True])
def test_shared_mode_is_unchanged_against_the_fixed_seed_reference(ordered):
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny",), overrides={"heads.ordered_means": ordered})
    x, y = data()
    fit_scalers(model, x, y)
    out = model.eval()(x)
    for k, ref in SHARED_REFERENCE[ordered].items():
        assert float(out[k].detach().double().sum()) == pytest.approx(ref, rel=1e-5, abs=1e-9), k


def test_per_target_has_the_same_output_keys_and_shapes_as_shared():
    shared, x, _ = fitted("tiny")
    per, _, _ = fitted("tiny", "branched")
    a, b = shared(x), per(x)
    ref = {k: v.shape for k, v in a.items()}
    assert {k: v.shape for k, v in b.items() if k in ref} == ref
    extra = set(b) - set(a)
    assert extra == {"y_close_decision_logits", "y_close_difficulty", "y_close_ridge"}
    assert b["y_close_decision_logits"].shape == (x.shape[0], 3)
    plain = build_modular(T, F, preset=("tiny",), overrides={"towers.split": "per_target"})
    fit_scalers(plain, *data())
    assert set(plain(x)) == set(a)


def test_per_target_stage_layout_and_flow_names():
    model, x, _ = fitted("tiny", "branched")
    rows = {r["stage"]: r for r in model.describe()}
    for g in ("mean", "uncertainty", "confidence", "classification"):
        for t in TARGETS:
            assert rows[f"towers.{g}.{t}"]["writes"] == [f"z.{g}.{t}"] and rows[f"towers.{g}.{t}"]["trunk_grad"] == 0.0
    assert rows["towers.decision"]["writes"] == ["z.decision"] and rows["heads.decision"]["reads"] == ["z.decision"]
    assert "z.uncertainty.close" in rows["heads"]["reads"]
    assert sum(r["n_params"] for r in rows.values()) == sum(p.numel() for p in model.parameters())
    assert all(p in dict(model.named_modules()) for p in model.default_probe_points)


@pytest.mark.parametrize("names", [("tiny",), ("tiny", "branched"), ("tiny", "branched", "moe4"),
                                   ("tiny", "branched", "bayes_last")])
def test_per_target_param_groups_are_a_partition(names):
    model, _, _ = fitted(*names)
    groups = model.param_groups()
    ids = [id(p) for ps in groups.values() for p in ps]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    if "branched" in names:
        expected = {f"{k}.{t}" for k in ("towers.mean", "towers.uncertainty", "towers.confidence",
                                         "towers.classification", "heads.mean", "heads.evidence",
                                         "heads.confidence", "heads.classification") for t in TARGETS}
        assert expected | {"stem", "trunk", "towers.decision", "heads.decision", "trunk_objective"} <= set(groups)
        assert "towers.mean" not in groups and "heads.mean" not in groups


def test_shared_mode_keeps_todays_group_names():
    model, _, _ = fitted("tiny")
    assert list(model.param_groups()) == ["stem", "trunk", "towers.mean", "towers.uncertainty", "towers.confidence",
                                          "towers.classification", "heads.mean", "heads.evidence",
                                          "heads.confidence", "heads.classification"]


@pytest.mark.parametrize("target", TARGETS)
def test_isolation_no_loss_of_a_target_reaches_another_targets_parameters_or_the_trunk(target):
    model, x, _ = fitted("tiny", "branched")
    grads = _grads(model, _target_loss(model(x), target))
    own = {n for n in grads if _target_of(n) == target}
    assert own and any(_live(grads[n]) for n in own)
    for g in ("mean", "uncertainty", "confidence", "classification"):   # every one of this target's towers learns
        assert any(_live(grads[n]) for n in own if n.startswith(f"towers.{g}.")), g
    for n, g in grads.items():
        if n in own:
            continue
        assert not _live(g), f"the {target} loss reaches {n}"


def test_isolation_of_the_mean_alone():
    model, x, _ = fitted("tiny", "branched")
    out = model(x)
    for target in TARGETS:
        grads = _grads(model, out[f"y_{target}"].sum())
        live = {n for n, g in grads.items() if _live(g)}
        assert live and all(_target_of(n) == target and (n.startswith("towers.mean.") or n.startswith("heads.mean."))
                            for n in live), live


def test_decision_logits_reach_only_the_decision_branch():
    model, x, _ = fitted("tiny", "branched")
    grads = _grads(model, model(x)["y_close_decision_logits"].square().sum())
    live = {n for n, g in grads.items() if _live(g)}
    assert live and all(n.startswith(("towers.decision.", "decision_head.")) for n in live), live
    groups = model.param_groups()
    allowed = {id(p) for g in ("towers.decision", "heads.decision") for p in groups[g]}
    assert {id(dict(model.named_parameters())[n]) for n in live} <= allowed
    assert {n for n, g in grads.items() if n.startswith("decision_head.")} and any(
        _live(g) for n, g in grads.items() if n.startswith("towers.decision."))


def test_decision_tower_can_push_the_trunk_when_asked():
    model, x, _ = fitted("tiny", "branched", **{"overrides": {"towers.decision.trunk_grad": 1.0}})
    grads = _grads(model, model(x)["y_close_decision_logits"].sum())
    assert any(_live(g) for n, g in grads.items() if n.startswith(("stem.", "trunk.")))


def test_ordered_means_with_per_target_raises():
    with pytest.raises(ValueError, match="ordered_means"):
        build_modular(T, F, preset=("tiny", "branched"), overrides={"heads.ordered_means": True})
    with pytest.raises(ValueError, match="ordered_means"):
        preset("small").updated({"towers.split": "per_target", "heads.ordered_means": True})
    with pytest.raises(ValueError, match="split"):
        preset("small").updated({"towers.split": "nope"})


def test_per_target_with_a_subset_of_targets_and_without_classification():
    model = build_modular(T, F, preset=("tiny", "branched"), price_targets=["close"],
                          head_types={"close": ["nig_regression"]})
    fit_scalers(model, *data())
    out = model(data()[0])
    assert {k for k in out if k.startswith("y_close")} >= {"y_close", "y_close_nu", "y_close_decision_logits"}
    assert "y_close_class_logits" not in out and not any(k.startswith("y_high") for k in out)


def test_per_target_checkpoint_round_trip(tmp_path):
    model, x, _ = fitted("tiny", "branched")
    model.eval()
    ref = model(x)
    torch.save(model.state_dict(), tmp_path / "m.pt")
    torch.manual_seed(7)
    fresh = build_modular(T, F, preset=("tiny", "branched")).eval()
    fresh.load_state_dict(torch.load(tmp_path / "m.pt"))
    out = fresh(x)
    assert set(out) == set(ref) and all(torch.equal(out[k], ref[k]) for k in ref)


def test_per_target_bayes_mean_layer_gives_an_eval_epistemic_per_target():
    model, x, _ = fitted("tiny", "branched", "bayes_last")
    out = model.eval()(x)
    assert all(bool(torch.isfinite(out[f"y_{t}_epistemic"]).all()) for t in TARGETS)


def test_contract_lists_the_decision_output_as_a_registered_kind():
    model, x, _ = fitted("tiny", "branched")
    kinds = {o.name: o.head_kind for o in contract_of(model, x[:4]).outputs}
    assert kinds["y_close_decision_logits"] == "decision"


def test_the_trunk_objective_reads_the_expert_stage_output():
    model, x, _ = fitted("tiny", "moe2", "difficulty", **{"overrides": {"trunk_objective.reads_h": "h.moe"}})
    assert next(r for r in model.describe() if r["stage"] == "trunk_objective")["reads"] == ["x", "h.moe"]
    grads = _grads(model, model(x)["y_close_difficulty"].sum())
    assert any(_live(g) for n, g in grads.items() if n.startswith("experts."))
    default, x2, _ = fitted("tiny", "moe2", "difficulty")
    assert next(r for r in default.describe() if r["stage"] == "trunk_objective")["reads"] == ["x", "h"]
    assert not any(_live(g) for n, g in _grads(default, default(x2)["y_close_difficulty"].sum()).items()
                   if n.startswith("experts."))
    with pytest.raises(ValueError, match="h.moe"):
        build_modular(T, F, preset=("tiny", "difficulty"), overrides={"trunk_objective.reads_h": "h.moe"})
    with pytest.raises(ValueError, match="reads_h"):
        preset("difficulty").updated({"trunk_objective.reads_h": "x"})


def test_todays_trainer_trains_the_branched_model_and_ignores_the_decision_output():
    torch.manual_seed(0)
    model = build_model(ModelSettings("modular", {"preset": ["tiny", "branched"]}), T, F)
    x, y = data(n=64)
    model.fit_state(x, y)
    tr = flat_run._trainer(RunSettings(run_dir="unused"), model, tuple(TARGET_COLUMNS))
    assert isinstance(tr, Trainer)
    x2, y2 = data(n=32, seed=3)
    result = tr.fit(x, y, x2, y2, FitSettings(epochs=2, batch_size=16,
                                              early_stop=EarlyStopSettings(restore_best_weights=False)))
    assert result.epochs_done == 2
    assert all(math.isfinite(v) for h in result.history for k, v in h.items() if k.startswith(("train_", "val_"))
               and isinstance(v, float))


# ------------------------------------------------------------------ H14: the towers also read the input's last bars

def test_tail4_adds_a_parameter_free_input_and_keeps_the_isolation():
    model, x, _ = fitted("tiny", "branched", "tail4")
    tails = [st.module for st in model._plan if isinstance(st.module, TailInput)]
    assert len(tails) == 1 and not list(tails[0].parameters())
    assert not any(k.startswith("tail") for k in model.state_dict())          # the stem's scaler is saved once
    flow = model.forward_flow(x)
    assert flow.get("x.tail", "test").shape == (len(x), 4 * F)
    for target in TARGETS:                                                     # still only its own branch
        grads = _grads(model, _target_loss(model(x), target))
        assert not any(_live(g) for n, g in grads.items() if _target_of(n) not in (target,)), target


def test_tail4_towers_read_the_last_bars():
    model, x, _ = fitted("tiny", "branched", "tail4")
    model.eval()
    x2 = x.clone()
    x2[:, -1, :] += 1.0                                       # change only the last bar: the tail sees it directly
    base, moved = model(x), model(x2)
    assert not torch.allclose(base["y_close"], moved["y_close"])
    with pytest.raises(ValueError, match="tail_bars"):
        build_modular(T, F, preset=("tiny",), overrides={"stem.tail_bars": -1})


def test_skip_mlp_starts_as_its_linear_path_and_then_learns_both():
    from nig_timenet_torch.model.modular.settings import BayesSettings, TowerSettings
    from nig_timenet_torch.model.modular.towers import build_tower
    torch.manual_seed(0)
    tower, width = build_tower(TowerSettings(kind="skip_mlp", width=8, dropout=0.0), 6, BayesSettings())
    x = torch.randn(5, 6)
    assert width == 8 and torch.equal(tower(x), tower.body.linear(x))
    tower(x).square().sum().backward()
    assert tower.body.linear.weight.grad.abs().sum() > 0 and tower.body.out.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="depth"):
        build_tower(TowerSettings(kind="skip_mlp", depth=0), 6, BayesSettings())


def test_direct_preset_reads_the_whole_window_and_has_no_decision_head():
    from nig_timenet_torch.model.modular.assembly import build_modular
    from nig_timenet_torch.model.scalers import fit_scalers
    torch.manual_seed(0)
    x = torch.randn(16, 32, F)
    model = build_modular(32, F, preset=("direct",))
    fit_scalers(model, x, {**{f"y_{t}_reg": torch.randn(16) for t in ("high", "low", "close")}})
    model.eval()
    moved = x.clone()
    moved[:, 3, 2] += 1.0                                          # one early bar of one channel
    a, b = model(x), model(moved)
    assert "y_close_decision_logits" not in a and not torch.allclose(a["y_close"], b["y_close"])
    a["y_close"].sum().backward()
    assert all(p.grad is None or not p.grad.any() for p in model.param_groups()["trunk"])
