"""The trainer-agnostic model interface: extra_losses, param_groups, set_trainable, fit_state (plan section 3.6)."""

import math

import pytest
import torch
from torch import nn

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.model.architectures import ModelSettings, build_model
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.scalers import fit_scalers
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow.settings import RunSettings
from tests.model.modular.helpers import F, T, data, fitted

PRESETS = [("tiny",), ("tiny", "moe4", "difficulty"), ("tiny", "fixed3")]


def test_extra_losses_empty_by_default_and_the_router_term_only_in_training():
    model, x, _ = fitted("tiny")
    model(x)
    assert model.extra_losses() == {} and float(model.regularization_loss()) == 0.0
    model, x, _ = fitted("tiny", "moe4", overrides={"router.z_loss": 0.5})
    model.train()
    model(x)
    losses = model.extra_losses()
    assert list(losses) == ["router"] and float(losses["router"].detach()) > 0
    assert torch.equal(model.regularization_loss(), sum(losses.values()))
    model.eval()
    model(x)
    assert model.extra_losses() == {} and float(model.regularization_loss()) == 0.0


def test_any_module_at_any_depth_with_extra_loss_is_collected():
    class Penalty(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def extra_loss(self):
            return None if self.v is None else torch.tensor(self.v)

    model, _, _ = fitted("tiny")
    model.towers["mean"].add_module("deep", nn.Sequential(Penalty(2.0), nn.Sequential(Penalty(3.0), Penalty(None))))
    losses = model.extra_losses()
    assert sorted(losses) == ["towers.mean.deep.0", "towers.mean.deep.1.0"]
    assert float(model.regularization_loss()) == pytest.approx(5.0)


@pytest.mark.parametrize("preset", PRESETS)
def test_param_groups_partition_the_parameters(preset):
    model, _, _ = fitted(*preset)
    groups = model.param_groups()
    ids = [id(p) for ps in groups.values() for p in ps]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    assert {"stem", "trunk", "towers.mean", "heads.mean", "heads.evidence", "heads.confidence"} <= set(groups)
    assert ("experts" in groups) == ("moe4" in preset or "fixed3" in preset)
    assert ("trunk_objective" in groups) == ("difficulty" in preset)


def test_set_trainable_freezes_everything_else_through_one_optimizer_step():
    model, x, _ = fitted("tiny", "moe4", "difficulty")
    model.train()
    mine = ["towers.confidence", "heads.confidence"]
    model.set_trainable(mine)
    assert model.trainable_groups() == mine
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    out = model(x)
    sum(v.float().sum() for v in out.values()).backward()
    opt.step()
    owned = {id(p) for g in mine for p in model.param_groups()[g]}
    for n, p in model.named_parameters():
        same = torch.equal(before[n], p.detach())
        assert same != (id(p) in owned), n
    model.set_trainable("all")
    assert set(model.trainable_groups()) == set(model.param_groups())
    assert all(p.requires_grad for p in model.parameters())
    with pytest.raises(KeyError, match="unknown parameter group.*known: "):
        model.set_trainable(["towers.nope"])


def test_fit_state_is_fit_scalers():
    torch.manual_seed(0)
    a, b = (build_modular(T, F, preset=("tiny", "difficulty")) for _ in range(2))
    b.load_state_dict(a.state_dict())
    x, y = data()
    assert a.fit_state(x, y) == fit_scalers(b, x, y)


def test_todays_trainer_still_trains_the_moe4_difficulty_model():
    torch.manual_seed(0)
    model = build_model(ModelSettings("modular", {"preset": ["tiny", "moe4", "difficulty"]}), T, F)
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


def test_a_frozen_router_keeps_its_balancing_bias():
    from tests.model.modular.helpers import fitted as _fitted
    model, x, _ = _fitted("tiny", "moe4")
    model.train()
    model.set_trainable([g for g in model.param_groups() if g != "router"])
    before = model.router.bias.clone()
    model(x)
    assert torch.equal(model.router.bias, before)
    model.set_trainable("all")
    model(x)
    assert not torch.equal(model.router.bias, before)
