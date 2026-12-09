"""Competitive (winner-take-all) experts: the winner is the lowest-loss expert, only it is trained on the row, the
router learns the winner, the handicap spreads the rows."""

import math

import pytest
import torch

from nig_timenet_torch.core.seeds import seed_everything
from nig_timenet_torch.model.architectures import ModelSettings, build_model
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.competition import abs_error_criterion, nig_nll_rows
from nig_timenet_torch.model.scalers import fit_scalers
from nig_timenet_torch.trainer.tasks import evidential_task_loss
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from tests.model.modular.helpers import TARGETS, F, T, fitted
from tests.trainer.fixture_setup import load_fixture, trainer_config


def _begin(model, y):
    model.begin_competition({head_spec("nig_regression", t).output_keys["mu"]: y[f"y_{t}_reg"] for t in TARGETS})


def test_the_row_nll_is_the_evidential_losss_nig_base():
    g = torch.Generator().manual_seed(1)
    err, nu, alpha, beta = (torch.rand(40, generator=g) + o for o in (-0.5, 0.1, 1.1, 0.2))
    cfg = {"output_keys": {"mu": "m", "nu": "n", "alpha": "a", "beta": "b"}, "lambda_reg_var": "lr", "beta_nll": 0.0,
           "beta_nll_normalize": False, "use_calibration_loss": False}
    _, stats = evidential_task_loss(err, {"m": torch.zeros(40), "n": nu, "a": alpha, "b": beta}, cfg, {"lr": 0.0})
    assert torch.allclose(nig_nll_rows(err, nu, alpha, beta).mean(), stats["nig_base"], atol=1e-5)


def test_eval_gives_the_routers_hard_choice_one_row_per_input_row():
    model, x, _ = fitted("tiny", "comp2")
    model.eval()
    out = model(x)
    assert all(v.shape[0] == len(x) for v in out.values())
    gates = model.forward_flow(x).get("gates", "test")
    assert gates.shape == (len(x), 2) and torch.equal(gates.sum(-1), torch.ones(len(x)))
    stats = model.router_stats()
    assert abs(sum(stats["row_share"]) - 1) < 1e-6 and "winner_agree" not in stats


def test_only_the_winner_is_trained_on_a_row():
    model, x, y = fitted("tiny", "comp2")
    model.router.handicap.copy_(torch.tensor([0.0, 100.0]))   # expert 1 can never win
    model.router.rate = 0.0
    model.train()
    _begin(model, y)
    out = model(x)
    loss = sum(out[head_spec("nig_regression", t).output_keys["mu"]].sum() for t in TARGETS)
    w = model.experts.routed.w[0]
    g = torch.autograd.grad(loss, w, allow_unused=True)[0]
    assert g[0].abs().sum() > 0 and torch.equal(g[1], torch.zeros_like(g[1]))
    assert model.router_stats()["win_share"] == [1.0, 0.0]


@pytest.mark.parametrize("preset, score", [("comp2", lambda e, nu, a, b, y: nig_nll_rows(e, nu, a, b)),
                                           ("comp2_abs", abs_error_criterion)])
def test_the_winner_is_the_lowest_loss_expert(preset, score):
    model, x, y = fitted("tiny", preset)
    model.eval()                      # no dropout in the experts and towers ...
    model.router.train()              # ... while the router assigns winners
    model.router.rate = 0.0
    _begin(model, y)
    flow = model.forward_flow(x)
    raw = {k: flow.get(k, "test") for st in model._output_stages for k in st.writes}
    k = head_spec("nig_regression", "close").output_keys
    mu, nu, alpha, beta = (raw[k[r]].reshape(len(x), 2) for r in ("mu", "nu", "alpha", "beta"))
    yy = y["y_close_reg"][:, None]
    winner = score(yy - mu, nu, alpha, beta, yy).argmin(-1)
    picked = model.router.select(raw, len(x), model.nig_targets)
    assert torch.equal(picked[k["mu"]], mu[torch.arange(len(x)), winner].reshape(-1, 1))
    assert torch.equal(picked[k["beta"]], beta[torch.arange(len(x)), winner].reshape(-1, 1))


def test_the_router_is_trained_on_the_winner_and_the_experts_do_not_get_that_loss():
    model, x, y = fitted("tiny", "comp2")
    model.train()
    _begin(model, y)
    model(x)
    ce = model.extra_losses()
    assert list(ce) == ["router"] and ce["router"].item() > 0
    grads = torch.autograd.grad(ce["router"], list(model.router.parameters()))
    assert all(g.abs().sum() > 0 for g in grads)
    expert_grads = torch.autograd.grad(ce["router"], list(model.experts.parameters()), allow_unused=True)
    assert all(g is None for g in expert_grads)
    model.eval()
    model(x)
    assert model.extra_losses() == {}


def test_the_handicap_penalises_the_expert_that_wins_most_rows():
    model, x, y = fitted("tiny", "comp2")
    model.router.handicap.copy_(torch.tensor([-100.0, 0.0]))   # expert 0 wins every row
    model.train()
    _begin(model, y)
    model(x)
    h = model.router.handicap
    assert h[0] > -100.0 and h[1] == 0.0 - model.router.rate     # share 1 -> its handicap up; share 0 -> down
    model.router.rate = 0.0
    before = model.router.handicap.clone()
    model(x)
    assert torch.equal(model.router.handicap, before)         # bias_rate 0 = no balancing


def test_the_handicap_does_not_move_in_eval_or_without_targets():
    model, x, _ = fitted("tiny", "comp2")
    before = model.router.handicap.clone()
    model.train()
    model(x)                                                   # no begin_competition: the router picks
    assert model.extra_losses() == {} and torch.equal(model.router.handicap, before)
    model.eval()
    model(x)
    assert torch.equal(model.router.handicap, before)


@pytest.mark.parametrize("overrides, text", [({"experts.n_shared": 1}, "no shared expert"),
                                             ({"stem.tail_bars": 4}, "h.moe"),
                                             ({"experts.n_routed": 1}, "n_routed >= 2")])
def test_a_competitive_build_that_cannot_work_raises(overrides, text):
    with pytest.raises(ValueError, match=text):
        build_modular(T, F, preset=("tiny", "comp2"), overrides=overrides)


def test_trainer_fit_with_competitive_experts():
    seed_everything(0)
    x, y = load_fixture(160)
    model = build_model(ModelSettings("modular", {"preset": ["tiny", "comp2"]}), x.shape[1], x.shape[2])
    fit_scalers(model, x[:96], {k: v[:96] for k, v in y.items()})
    trainer = Trainer(model, trainer_config(), optimizer=lambda ps: torch.optim.AdamW(ps, lr=1e-3))
    result = trainer.fit(x[:96], {k: v[:96] for k, v in y.items()}, x[96:], {k: v[96:] for k, v in y.items()},
                         FitSettings(epochs=2, batch_size=32, early_stop=EarlyStopSettings(restore_best_weights=False)))
    assert result.epochs_done == 2
    assert all(math.isfinite(v) for h in result.history for k, v in h.items()
               if k.startswith(("train_", "val_")) and isinstance(v, float))
    assert model._competitive and not model.router._targets      # the trainer cleared the targets after every step
    assert math.isfinite(sum(model.router.bias_values()))
