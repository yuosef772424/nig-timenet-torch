"""Winner-takes-all decision experts (model/modular/wta.py, the payoff's wta path in trainer/objectives.py;
docs/plans/2026-12-10-noise-experts.md): the band, the noise cap, one expert per row, the gate, the branch audit."""

import math

import pytest
import torch

from nig_timenet_torch.model.modular.assembly import build_modular
from nig_timenet_torch.model.modular.settings import TowerSettings
from nig_timenet_torch.model.modular.wta import EXPERT_KEY, GATE_KEY, LOGITS_KEY, NOISE_KEY, WTADecision, assign_wta
from nig_timenet_torch.model.scalers import fit_scalers
from nig_timenet_torch.trainer.branch_audit import branch_audit
from nig_timenet_torch.trainer.objectives import (
    OBJECTIVE_TERMS,
    PATH_KEY,
    TermContext,
    _pay,
    _payoff_move,
    _term,
    resolve_objectives,
)
from nig_timenet_torch.trainer.targets import resolve_targets
from nig_timenet_torch.workflow.flat_run import trainer_config
from tests.model.modular.helpers import TARGETS, F, T, data


@pytest.mark.parametrize("b,k,noise", [(64, 4, 0.0), (512, 4, 0.1), (100, 3, 0.3), (37, 3, 0.0), (512, 4, 0.0)])
@pytest.mark.parametrize("skew", [0.0, 3.0])
def test_assignment_holds_the_band_and_the_noise_share(b, k, noise, skew):
    g = torch.Generator().manual_seed(b + k)
    fit = torch.randn(b, k, generator=g)
    fit[:, 0] += skew                                   # one expert fits every row best: the band must cap it
    a = assign_wta(fit, 0.10, 0.40, noise)
    n_noise = int(math.floor(noise * b))
    assert int((a == k).sum()) == n_noise and bool(((a >= 0) & (a <= k)).all())
    m = b - n_noise
    counts = torch.bincount(a[a < k], minlength=k)
    assert int(counts.sum()) == m
    assert int(counts.min()) >= math.floor(0.10 * m) and int(counts.max()) <= math.ceil(0.40 * m), counts
    if n_noise:      # the noise rows are those whose best fit is the lowest
        best = fit.max(dim=1).values
        assert float(best[a == k].max()) <= float(best[a < k].min())


def test_assignment_is_the_argmax_when_the_band_does_not_bind():
    fit = torch.eye(4).repeat(25, 1)                    # 100 rows, 25 per expert, each row's best expert is clear
    assert torch.equal(assign_wta(fit, 0.10, 0.40), fit.argmax(dim=1))


def test_an_infeasible_band_raises():
    with pytest.raises(ValueError, match="band"):
        assign_wta(torch.randn(10, 4), 0.3, 0.4)


def _wta_model(*extra):
    torch.manual_seed(0)
    model = build_modular(T, F, preset=("tiny", "branched", *extra))
    x, y = data(64)
    fit_scalers(model, x, y)
    y = {k: v[:, None] for k, v in y.items()}
    y[PATH_KEY] = torch.randn(64, 5, generator=torch.Generator().manual_seed(1)) * 0.01
    return model, x, y


def _payoff(**opts):
    return _term({"kind": "payoff", "bar": 5, "flat_cost": 0.0, **opts})


@pytest.mark.parametrize("extra,n_out", [(("wta4",), 4), (("wtan4",), 5)])
def test_outputs_and_the_book_logits_are_the_real_experts_mixture(extra, n_out):
    model, x, _ = _wta_model(*extra)
    out = model.eval()(x)
    assert out[EXPERT_KEY].shape == (64, 4, 3) and out[GATE_KEY].shape == (64, n_out)
    assert (NOISE_KEY in out) == (n_out == 5)
    g = torch.softmax(out[GATE_KEY][:, :4], dim=-1)
    mix = (g[:, :, None] * torch.softmax(out[EXPERT_KEY], dim=-1)).sum(1)
    assert torch.allclose(torch.softmax(out[LOGITS_KEY], dim=-1), mix, atol=1e-6)
    assert torch.allclose(torch.exp(out[LOGITS_KEY]).sum(-1), torch.ones(64), atol=1e-5)
    assert list(g for g in model.param_groups() if "decision" in g) == ["heads.decision"]


@pytest.mark.parametrize("extra", [("wta4",), ("wtan4",)])
def test_each_rows_loss_reaches_only_its_assigned_expert(extra):
    model, x, y = _wta_model(*extra)
    term = _payoff(wta_gate_weight=0.0)
    ctx = TermContext({}, {})
    out = model(x)
    noise = NOISE_KEY in out
    leaves = {k: out[k].detach().requires_grad_(True) for k in (EXPERT_KEY, NOISE_KEY) if k in out}
    loss, _ = OBJECTIVE_TERMS.get("payoff")({**out, **leaves}, y, term, ctx)
    g = torch.autograd.grad(loss, list(leaves.values()))
    per = torch.cat([g[0].abs().sum(-1)] + ([g[1].abs().sum(-1)[:, None]] if noise else []), dim=1)   # (B, E)
    # the same assignment, rebuilt: standardised payoff + 0.5 x the gate's log-probability, band 10-40 %
    experts = torch.cat([out[EXPERT_KEY]] + ([out[NOISE_KEY][:, None]] if noise else []), dim=1).detach()
    r, w = _payoff_move(out, y, term, ctx)
    pay = _pay(torch.softmax(experts, dim=-1), r, w, term)[:, :4]
    z = (pay - pay.mean()) / pay.std()
    a = assign_wta(z + 0.5 * torch.log_softmax(out[GATE_KEY][:, :4].detach(), -1), 0.1, 0.4,
                   0.1 if noise else 0.0, noise_fit=z)
    live = per > 0
    assert bool((live.sum(1) <= 1).all())                    # at most one expert per row (flat-only rows: none)
    rows = live.any(1)
    assert rows.float().mean() > 0.9 and torch.equal(live[rows].float().argmax(1), a[rows])
    assert int((a == 4).sum()) == (6 if noise else 0)        # floor(0.1 x 64) noise rows


def test_the_gate_learns_only_from_its_cross_entropy_and_never_reaches_the_trunk():
    model, x, y = _wta_model("wtan4")
    term = _payoff(wta_gate_weight=1.0)
    loss, st = OBJECTIVE_TERMS.get("payoff")(model(x), y, term, TermContext({}, {}))
    named = dict(model.named_parameters())
    grads = dict(zip(named, torch.autograd.grad(loss, list(named.values()), allow_unused=True), strict=True))
    live = {n for n, g in grads.items() if g is not None and bool((g != 0).any())}
    assert live and all(n.startswith("decision_head.") for n in live), live
    assert any(n.startswith("decision_head.gate.") for n in live)
    assert {"gate_ce", "gate_acc", "share_noise", "share_max", "share_min"} <= set(st)


@pytest.mark.parametrize("extra", [("wta4",), ("wtan4",)])
def test_branch_audit_passes_with_the_branched_preset(extra):
    model, x, y = _wta_model(*extra)
    cfg = trainer_config(TARGETS, 0.0, aux_kinds=model.aux_kinds, aux_options=model.aux_options)
    cfg["loss"]["use_uncertainty_weighting"] = False
    tcfg = resolve_targets(cfg)
    objs = resolve_objectives({"preset": "branched", "options": {"decision": {"payoff": 1.0},
                                                                 "payoff_options": {"bar": 5}}}, model, tcfg)
    assert dict((o.name, o.branch) for o in objs)["decision"] == ("heads.decision",)
    report = branch_audit(model, objs, x, y, TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1}))
    assert report["objectives"]["decision"]["heads.decision"] > 0


def _toy(seed: int, prior: float, steps: int = 400) -> float:
    """The mixture's hit rate on fresh rows after training two linear experts on the two-regime toy."""
    torch.manual_seed(seed)
    n, d = 512, 4
    module = WTADecision(TowerSettings(depth=0, trunk_grad=0.0), d, None, 2, 0)
    opt = torch.optim.Adam(module.parameters(), lr=0.05)
    term = _payoff(bar=1, cost_per_side=0.0, wta_cap_min=0.25, wta_cap_max=0.75, wta_gate_prior=prior)
    gen = torch.Generator().manual_seed(seed)

    def batch():
        z = torch.randn(n, d, generator=gen)
        r = torch.where(z[:, 0] > 0, 1.0, -1.0) * torch.sign(z[:, 1]) * 0.01
        return z, {PATH_KEY: r[:, None]}

    for _ in range(steps):
        z, y = batch()
        loss, _ = OBJECTIVE_TERMS.get("payoff")(module(z), y, term, TermContext({}, {}))
        opt.zero_grad()
        loss.backward()
        opt.step()
    z, y = batch()
    with torch.no_grad():
        p = torch.softmax(module(z)[LOGITS_KEY], dim=-1)
    return float((((p[:, 0] - p[:, 1]) * y[PATH_KEY][:, 0]) > 0).float().mean())


def test_toy_two_regimes_the_gate_prior_lets_the_mixture_trade_both():
    """Rows with feature 0 > 0 pay long when feature 1 > 0; the others pay SHORT then. One linear expert cannot learn
    the interaction; two can, if the rows are split by something the gate sees. Assigned by the payoff alone, the
    experts split the rows by their outcome (no gate can route that); with the gate's prior they split by the
    inputs, and the mixture trades almost every row the right way on most seeds."""
    with_prior = [_toy(s, 0.5) for s in range(4)]
    without = [_toy(s, 0.0) for s in range(4)]
    assert sum(h > 0.9 for h in with_prior) >= 3, with_prior
    assert max(without) < 0.85, without
