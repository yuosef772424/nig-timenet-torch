"""Modular model MX8: BayesLinear (KL, exact predictive, extra_loss), the Bayesian mean head and tower."""

import pytest
import torch
from torch.distributions import Normal, kl_divergence

from nig_timenet_torch.model.architectures import ModelSettings, architecture_contract
from nig_timenet_torch.model.contract import check_contract
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.bayes import BayesLinear
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, T, data, fitted


def _layer(sd: float = 0.3, prior: float = 1.0, n_in: int = 4, n_out: int = 3) -> BayesLinear:
    torch.manual_seed(0)
    layer = BayesLinear(n_in, n_out, prior_sd=prior, init_sd=sd)
    return layer


def test_default_mean_layer_is_todays_model():
    torch.manual_seed(0)
    a = build_modular(T, F, preset=("tiny",))
    torch.manual_seed(0)
    b = build_modular(T, F, preset=("tiny",), overrides={"bayes.prior_sd": 3.0, "bayes.init_sd": 0.5})
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v.nan_to_num(-1.0), b.state_dict()[k].nan_to_num(-1.0)) for k, v in a.state_dict().items())
    x, y = data()
    for m in (a, b):
        fit_scalers(m, x, y)
    oa, ob = a.eval()(x), b.eval()(x)
    assert all(torch.equal(oa[k], ob[k]) for k in oa)


def test_kl_matches_torch_distributions_and_vanishes_at_the_prior():
    layer = _layer(sd=0.3, prior=0.7)
    with torch.no_grad():
        layer.weight.normal_()
        layer.bias.normal_()
    expected = 0.0
    for m, sd in zip((layer.weight, layer.bias), layer.sds(), strict=True):
        expected += kl_divergence(Normal(m, sd), Normal(torch.zeros_like(m), torch.full_like(m, 0.7))).sum()
    assert torch.allclose(layer.kl(), expected, rtol=1e-5)
    at_prior = _layer(sd=1.0, prior=1.0)
    with torch.no_grad():
        at_prior.weight.zero_()
        at_prior.bias.zero_()
    assert abs(float(at_prior.kl().detach())) < 1e-4


def test_exact_predictive_matches_sampled_weights():
    layer = _layer(sd=0.3)
    z = torch.randn(5, 4)
    mean, var = layer.predictive(z)
    sd_w, sd_b = layer.sds()
    g = torch.Generator().manual_seed(1)
    n = 20000
    w = layer.weight + sd_w * torch.randn(n, *sd_w.shape, generator=g)
    b = layer.bias + sd_b * torch.randn(n, *sd_b.shape, generator=g)
    out = torch.einsum("bi,noi->nbo", z, w) + b[:, None, :]
    assert torch.allclose(out.mean(0), mean, atol=0.03)
    assert torch.allclose(out.var(0).sum(0), var.sum(0), rtol=0.03)   # 20000 draws: ~1 % noise per entry
    assert torch.allclose(out.var(0), var, rtol=0.08)


def test_training_is_stochastic_eval_deterministic_and_gradients_reach_mean_and_rho():
    layer = _layer(sd=0.3)
    z = torch.randn(6, 4)
    layer.train()
    a, b = layer(z), layer(z)
    assert not torch.equal(a, b)
    a.sum().backward()
    assert all(p.grad is not None and bool((p.grad != 0).any()) for p in (layer.weight, layer.weight_rho))
    layer.eval()
    assert torch.equal(layer(z), layer(z)) and torch.equal(layer(z), layer.predictive(z)[0])


def test_extra_loss_is_kl_per_training_row():
    layer = _layer()
    layer.train()
    with pytest.raises(RuntimeError, match="n_train is not set"):
        layer.extra_loss()
    layer.fit_from_rows(torch.zeros(50, 2, 2), {})
    assert torch.allclose(layer.extra_loss(), layer.kl() / 50)
    assert layer.eval().extra_loss() is None


def test_fit_scalers_sets_n_train_and_the_model_exposes_it():
    model, x, _ = fitted("tiny", "bayes_last", "bayes_tower")
    layers = [m for m in model.modules() if isinstance(m, BayesLinear)]
    assert len(layers) == 2 and all(float(m.n_train) == x.shape[0] for m in layers)
    model.train()
    assert all(m.extra_loss() is not None for m in layers)


def test_bayes_last_eval_epistemic_is_the_exact_predictive_sd():
    model, x, _ = fitted("tiny", "bayes_last", overrides={"bayes.init_sd": 0.2})
    nig = fitted("tiny")[0].eval()(x)
    model.eval()
    flow = model.forward_flow(x)
    out = {k: flow.get(k, "test") for k in model._plan[-1].writes}
    sd = model.heads.mean.fc.predictive(flow.get("z.mean", "test"))[1].sqrt()
    s = float(model.heads.mean.fitted_scale())
    col = model.heads.mean.targets.index("close")
    for t in model.nig_targets:
        assert torch.allclose(out[f"y_{t}_epistemic"], s * sd[:, col:col + 1], rtol=1e-5)
    assert not torch.allclose(out["y_close_epistemic"], nig["y_close_epistemic"])
    model.train()
    again = model(x)
    assert not torch.allclose(again["y_close_epistemic"], out["y_close_epistemic"])   # training: the NIG epistemic


def test_output_contract_unchanged_by_the_bayes_presets():
    model, x, _ = fitted("tiny", "bayes_last", "bayes_tower")
    check_contract(model, architecture_contract(ModelSettings("tiny_mlp"), T, F), x[:4])


def test_epistemic_grows_away_from_the_data():
    torch.manual_seed(0)
    layer = BayesLinear(1, 1, prior_sd=1.0, init_sd=0.3)
    n = 200
    z = torch.randn(n, 1)
    y = 2.0 * z + 0.1 * torch.randn(n, 1)
    layer.fit_from_rows(z, {})
    opt = torch.optim.Adam(layer.parameters(), lr=0.05)
    layer.train()
    for _ in range(200):
        opt.zero_grad()
        nll = 0.5 * ((layer(z) - y) / 0.1).square().mean()
        (nll + layer.extra_loss()).backward()
        opt.step()
    layer.eval()
    var0 = layer.predictive(torch.zeros(1, 1))[1]
    var5 = layer.predictive(torch.full((1, 1), 5.0))[1]
    assert float(var5.sqrt()) > float(var0.sqrt())


@pytest.mark.parametrize("presets", [("tiny", "bayes_last", "bayes_tower", "moe4", "difficulty"),
                                     ("tiny", "bayes_tower", "moe4_dense")])
def test_bayes_presets_build_together_with_experts_and_the_objective(presets):
    model, x, _ = fitted(*presets)
    out = model.eval()(x)
    assert out["y_close"].shape == (32, 1)
    assert any(r["kind"] == "bayes_mlp" for r in model.describe())


def test_the_kl_reaches_the_model_loss_terms_through_extra_losses():
    from tests.model.modular.helpers import fitted as _fitted
    model, x, _ = _fitted("tiny", "bayes_last", "moe4")
    model.train()
    model(x)
    terms = model.extra_losses()
    names = [n for n in terms if n.startswith("heads.mean")]
    assert names and all(float(terms[n]) > 0 for n in names)
    assert torch.allclose(model.regularization_loss(), sum(terms.values()))
    model.eval()
    assert not any(n.startswith("heads.mean") for n in model.extra_losses())
