"""heads.mean_init (2026-12-17): "zero" starts every row's mean at exactly 0 (no side favoured by the seed), the
default "torch" is today's model, and the zero layer still learns from the first step."""

import pytest
import torch

from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.settings import HeadSettings
from nig_timenet_torch.model.scalers import fit_scalers
from tests.model.modular.helpers import F, T, data

MU = head_spec("nig_regression", "close").output_keys["mu"]


def _model(**over):
    torch.manual_seed(0)
    m = build_modular(T, F, preset=("tiny",), overrides=over)
    x, y = data()
    fit_scalers(m, x, y)
    return m, x, y


def test_default_mean_init_is_todays_model():
    a, x, _ = _model()
    b, _, _ = _model(**{"heads.mean_init": "torch"})
    assert all(torch.equal(v.nan_to_num(-1.0), b.state_dict()[k].nan_to_num(-1.0)) for k, v in a.state_dict().items())


def test_zero_init_gives_a_zero_mean_on_every_row_and_changes_nothing_else():
    a, x, _ = _model()
    z, _, _ = _model(**{"heads.mean_init": "zero"})
    with torch.no_grad():
        out_a, out_z = a.eval()(x), z.eval()(x)
    assert torch.count_nonzero(out_z[MU]) == 0
    assert torch.count_nonzero(out_a[MU]) > 0          # the torch init leans (the seed picks the side)
    other = [k for k in out_a if k not in {head_spec("nig_regression", t).output_keys["mu"] for t in
                                           ("close", "high", "low")}]
    assert other and all(torch.equal(out_a[k], out_z[k]) for k in other)


def test_zero_init_layer_learns_from_the_first_step():
    z, x, _ = _model(**{"heads.mean_init": "zero"})
    out = z.train()(x)
    (out[MU] - 1.0).square().mean().backward()
    grads = [p.grad for n, p in z.named_parameters() if n.startswith("heads.mean") and p.grad is not None]
    assert grads and any(g.abs().sum() > 0 for g in grads)


def test_unknown_or_unsupported_mean_init_raises():
    with pytest.raises(ValueError, match="mean_init"):
        HeadSettings(mean_init="ones")
    with pytest.raises(ValueError, match="mean_init"):
        HeadSettings(mean_init="zero", mean_layer="bayes")


def test_default_mean_scale_is_todays_model():
    a, x, _ = _model()
    b, _, _ = _model(**{"heads.mean_scale": "label"})
    with torch.no_grad():
        oa, ob = a.eval()(x), b.eval()(x)
    assert all(torch.equal(oa[k], ob[k]) for k in oa)


def test_own_sd_mean_is_the_layer_times_the_rows_own_sd_and_leaves_the_sd_alone():
    a, x, _ = _model()
    b, _, _ = _model(**{"heads.mean_scale": "own_sd"})
    keys = head_spec("nig_regression", "close").output_keys
    with torch.no_grad():
        oa, ob = a.eval()(x), b.eval()(x)
        nu, alpha, beta = (oa[keys[k]] for k in ("nu", "alpha", "beta"))
        sd = torch.sqrt(beta * (1 + nu) / (nu * (alpha - 1)))
        s = a.heads.mean._s()
    torch.testing.assert_close(ob[MU], oa[MU] / s * sd)
    assert all(torch.equal(oa[k], ob[k]) for k in oa if k not in
               {head_spec("nig_regression", t).output_keys["mu"] for t in ("close", "high", "low")})


def test_own_sd_mean_does_not_send_the_mean_loss_into_the_uncertainty_branch():
    b, x, _ = _model(**{"heads.mean_scale": "own_sd"})
    out = b.train()(x)
    out[MU].square().mean().backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in b.heads.evidence.parameters())


def test_own_sd_needs_free_linear_means():
    with pytest.raises(ValueError, match="mean_scale"):
        HeadSettings(mean_scale="own_sd", ordered_means=True)
    with pytest.raises(ValueError, match="mean_scale"):
        HeadSettings(mean_scale="sd")
