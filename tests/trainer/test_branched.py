"""Branched training (trainer.objectives, trainer.branch_audit; owner 2026-12-06): every loss owns one branch, the
trunk learns only from its own objective, the audit refuses a leak; the path-aware direction loss and the payoff."""

import json

import pytest
import torch
from torch import nn

from nig_timenet_torch.trainer.branch_audit import BranchIsolationError, branch_audit
from nig_timenet_torch.trainer.objectives import (
    PATH_KEY,
    TERM_DEFAULTS,
    Objective,
    Term,
    TermContext,
    decision_probs,
    objective_loss,
    path_penalties,
    resolve_objectives,
)
from nig_timenet_torch.trainer.targets import resolve_targets
from nig_timenet_torch.trainer.trainer import FitSettings, Trainer
from nig_timenet_torch.workflow.flat_run import trainer_config

from .helpers import identity_for

TARGETS = ("high", "low", "close")
F, T, H = 4, 6, 8


class ToyBranched(nn.Module):
    """trunk -> h; per target and head group one tower reading h DETACHED (``leak`` = the close mean tower reads h
    with its gradient); the trunk's own head (difficulty) reads h; a decision tower reads h detached."""

    def __init__(self, leak: bool = False, decision: bool = True, untrained_extra: bool = False):
        super().__init__()
        self.leak = leak
        self.trunk = nn.Sequential(nn.Flatten(), nn.Linear(T * F, H), nn.GELU())
        self.towers = nn.ModuleDict({f"{g}_{t}": nn.Linear(H, 4) for g in ("mean", "unc", "conf", "cls")
                                     for t in TARGETS})
        self.mean = nn.ModuleDict({t: nn.Linear(4, 1) for t in TARGETS})
        self.evidence = nn.ModuleDict({t: nn.Linear(4, 3) for t in TARGETS})
        self.conf = nn.ModuleDict({t: nn.Linear(4, 1) for t in TARGETS})
        self.cls = nn.ModuleDict({t: nn.Linear(4, 1) for t in TARGETS})
        self.difficulty = nn.Linear(H, 1)
        self.ridge = nn.Linear(T * F, 1)
        self.decision = nn.Linear(H, 3) if decision else None
        self.spare = nn.Linear(2, 2) if untrained_extra else None

    def param_groups(self):
        g = {"trunk": list(self.trunk.parameters()),
             "trunk_objective": [*self.difficulty.parameters(), *self.ridge.parameters()]}
        for t in TARGETS:
            g[f"towers.mean.{t}"] = list(self.towers[f"mean_{t}"].parameters())
            g[f"heads.mean.{t}"] = list(self.mean[t].parameters())
            g[f"towers.uncertainty.{t}"] = list(self.towers[f"unc_{t}"].parameters())
            g[f"heads.evidence.{t}"] = list(self.evidence[t].parameters())
            g[f"towers.confidence.{t}"] = list(self.towers[f"conf_{t}"].parameters())
            g[f"heads.confidence.{t}"] = list(self.conf[t].parameters())
            g[f"towers.classification.{t}"] = list(self.towers[f"cls_{t}"].parameters())
            g[f"heads.classification.{t}"] = list(self.cls[t].parameters())
        if self.decision is not None:
            g["heads.decision"] = list(self.decision.parameters())
        if self.spare is not None:
            g["spare"] = list(self.spare.parameters())
        return g

    def forward(self, x):
        h = self.trunk(x)
        hd = h.detach()
        out = {}
        for t in TARGETS:
            z = self.towers[f"mean_{t}"](h if (self.leak and t == "close") else hd)
            out[f"y_{t}"] = self.mean[t](z)
            e = torch.nn.functional.softplus(self.evidence[t](self.towers[f"unc_{t}"](hd)))
            out[f"y_{t}_nu"], out[f"y_{t}_alpha"] = e[:, :1] + 0.1, e[:, 1:2] + 1.5
            out[f"y_{t}_beta"] = e[:, 2:] + 0.01
            out[f"y_{t}_confidence"] = torch.sigmoid(self.conf[t](self.towers[f"conf_{t}"](hd)))
            out[f"y_{t}_class_logits"] = torch.sigmoid(self.cls[t](self.towers[f"cls_{t}"](hd)))
        out["y_close_difficulty"] = self.difficulty(h)
        out["y_close_ridge"] = self.ridge(x.flatten(1))
        if self.decision is not None:
            out["y_close_decision_logits"] = self.decision(hd)
        return out


def _cfg(objectives: dict | None = None) -> dict:
    cfg = trainer_config(TARGETS, 0.0, aux_kinds={"close": ["difficulty"]}, aux_options={"difficulty": {"eps": 1e-4}})
    if objectives is not None:
        cfg["objectives"] = objectives
        cfg["loss"]["use_uncertainty_weighting"] = False   # Kendall mixes branches: refused with objectives
    return cfg


def _data(n: int = 64, k: int = 5, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, T, F, generator=g)
    y = {f"y_{t}_reg": torch.randn(n, 1, generator=g) * 0.02 for t in TARGETS}
    y.update({f"y_{t}_class": (torch.rand(n, 1, generator=g) > 0.5).float() for t in TARGETS})
    y[PATH_KEY] = torch.randn(n, k, generator=g) * 0.01
    return x, y


BRANCHED = {"preset": "branched", "options": {"decision": {"payoff": 1.0, "path_direction": 1.0}}}


def test_preset_gives_one_objective_per_branch_and_disjoint_groups():
    model = ToyBranched()
    objs = resolve_objectives(BRANCHED, model, resolve_targets(_cfg()))
    names = [o.name for o in objs]
    assert {"mean.close", "uncertainty.close", "confidence.close", "classification.close", "trunk", "decision"} \
        <= set(names)
    owned = [g for o in objs for g in o.branch]
    assert len(owned) == len(set(owned)) == len(model.param_groups())
    assert dict(zip(names, objs, strict=True))["trunk"].branch == ("trunk", "trunk_objective")


def test_audit_passes_on_an_isolated_model_and_every_loss_stays_in_its_branch():
    model = ToyBranched()
    tcfg = resolve_targets(_cfg())
    objs = resolve_objectives(BRANCHED, model, tcfg)
    x, y = _data()
    report = branch_audit(model, objs, x, y, TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1}))
    for o in objs:
        reached = {g for g, n in report["objectives"][o.name].items() if n > 0}
        assert reached and reached <= set(o.branch), (o.name, reached)
    # the trunk is reached by no branch loss
    assert all(report["objectives"][o.name]["trunk"] == 0.0 for o in objs if o.name != "trunk")


def test_audit_refuses_a_leaking_tower():
    model = ToyBranched(leak=True)
    tcfg = resolve_targets(_cfg())
    objs = resolve_objectives(BRANCHED, model, tcfg)
    x, y = _data()
    with pytest.raises(BranchIsolationError, match=r"mean\.close.*'trunk'"):
        branch_audit(model, objs, x, y, TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1}))


def test_audit_refuses_an_untrained_group_unless_allowed():
    model = ToyBranched(untrained_extra=True)
    tcfg = resolve_targets(_cfg())
    objs = resolve_objectives(BRANCHED, model, tcfg)
    x, y = _data()
    ctx = TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1})
    with pytest.raises(BranchIsolationError, match="spare"):
        branch_audit(model, objs, x, y, ctx)
    branch_audit(model, objs, x, y, ctx, allow_untrained=("spare",))


def test_a_group_owned_by_two_objectives_is_refused():
    model = ToyBranched()
    spec = {"list": [
        {"name": "a", "branch": ["heads.mean.close"], "terms": [{"kind": "nig_mean", "target": "close_reg"}]},
        {"name": "b", "branch": ["heads.mean.close"], "terms": [{"kind": "rank_ic", "target": "close_reg"}]}]}
    with pytest.raises(ValueError, match="owned by objectives 'a' and 'b'"):
        resolve_objectives(spec, model, resolve_targets(_cfg()))


def test_mixing_switches_are_refused_with_objectives():
    cfg = _cfg(BRANCHED)
    cfg["loss"]["use_uncertainty_weighting"] = True
    with pytest.raises(ValueError, match="use_uncertainty_weighting"):
        Trainer(ToyBranched(), cfg)


def test_nig_terms_read_the_other_branch_detached():
    model = ToyBranched()
    tcfg = resolve_targets(_cfg())
    x, y = _data()
    out = model(x)
    ctx = TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1})
    mean_loss, _ = objective_loss(Objective("m", ("x",), (Term("nig_mean", "close_reg"),)), out, y, ctx)
    unc_loss, _ = objective_loss(Objective("u", ("x",), (Term("nig_uncertainty", "close_reg"),)), out, y, ctx)
    g_mean = torch.autograd.grad(mean_loss, [out["y_close"], out["y_close_nu"]], allow_unused=True, retain_graph=True)
    g_unc = torch.autograd.grad(unc_loss, [out["y_close"], out["y_close_nu"]], allow_unused=True)
    assert g_mean[0] is not None and g_mean[1] is None
    assert g_unc[0] is None and g_unc[1] is not None


def test_fit_runs_branched_writes_the_audit_and_leaves_the_trunk_to_its_objective(tmp_path):
    torch.manual_seed(0)
    model = ToyBranched()
    trainer = Trainer(model, _cfg(BRANCHED), optimizer=lambda ps: torch.optim.Adam(ps, lr=1e-2))
    x, y = _data(96)
    xv, yv = _data(32, seed=1)
    fs = FitSettings(epochs=2, batch_size=32, seed=0, grad_clip_norm=1.0)
    res = trainer.fit(x, y, xv, yv, fs, run_dir=tmp_path / "run", identity=identity_for(fs))
    assert res.epochs_done == 2
    row = res.history[-1]
    assert all(torch.isfinite(torch.tensor(v)) for k, v in row.items() if isinstance(v, float))
    assert "train_mean.close_loss" in row and "train_decision_loss" in row
    audit = json.loads((tmp_path / "run" / "branch_audit.json").read_text())
    assert audit["owner"]["trunk"] == "trunk"


def test_path_penalties_follow_the_owner_schedule():
    w = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
    th = 0.0016
    path = torch.tensor([
        [0.01, 0.0, 0.0, 0.0, 0.0],       # right at bar 1
        [-0.01, 0.01, 0.0, 0.0, 0.0],     # wrong at bar 1, back above the entry + cost at bar 2
        [-0.01, -0.01, -0.005, 0.002, 0.0],   # back only at bar 4
        [-0.01, -0.01, -0.01, -0.01, -0.01],  # never within K
        [-0.01, 0.001, 0.0, 0.0, 0.02],   # bar 2 above the entry but not above the cost: counts at bar 5
    ])
    long_pen, short_pen = path_penalties(path, w, th)
    assert long_pen.tolist() == pytest.approx([0.0, 0.25, 0.75, 1.0, 0.9])
    assert short_pen.tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.0])
    rew, _ = path_penalties(path, w, th, reward=2.0)
    assert rew[0].item() == pytest.approx(-0.02)


def test_payoff_is_linear_in_the_move_and_flat_costs_its_price():
    out = {"y_close_decision_logits": torch.tensor([[20.0, 0.0, 0.0], [0.0, 0.0, 20.0]])}
    y = {PATH_KEY: torch.tensor([[0.03, 0.0], [0.03, 0.0]])}
    term = Term("payoff", None, 1.0, {**TERM_DEFAULTS["payoff"], "flat_cost": 0.0004})
    p = decision_probs(out, term)
    assert p[0, 0] > 0.999 and p[1, 2] > 0.999
    loss, _ = objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}))
    assert loss.item() == pytest.approx(-((0.03 - 0.0016) - 0.0004) / 2, abs=1e-5)


# ------------------------------------------------------------------ H13: the decision loss on one scale

def test_payoff_relative_subtracts_the_timestamp_mean_and_needs_groups():
    out = {"y_close_decision_logits": torch.tensor([[20.0, 0.0, 0.0]] * 4)}          # always long
    y = {PATH_KEY: torch.tensor([[0.03], [0.01], [0.02], [0.02]])}
    groups = torch.tensor([0, 0, 1, 1])
    term = Term("payoff", None, 1.0, {**TERM_DEFAULTS["payoff"], "relative": True, "cost_per_side": 0.0,
                                      "flat_cost": 0.0})
    loss, _ = objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}, groups))
    assert loss.item() == pytest.approx(0.0, abs=1e-6)          # +0.01, -0.01, 0, 0: a long book is market-neutral
    with pytest.raises(ValueError, match="whole-timestamp"):
        objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}))


def test_payoff_relative_median_and_clip_mad_bound_one_coins_pull():
    from nig_timenet_torch.trainer.objectives import _group_median
    g = torch.tensor([3, 3, 3, 3, 7, 7, 7])
    v = torch.tensor([0.0, 10.0, 1.0, 2.0, 5.0, -1.0, 4.0])
    assert torch.allclose(_group_median(v, g), torch.tensor([1.5] * 4 + [4.0] * 3))
    # one timestamp, 3 coins always long: a 0.30 jump shifts the mean by 0.10, the median not at all
    out = {"y_close_decision_logits": torch.tensor([[20.0, 0.0, 0.0]] * 3)}
    y = {PATH_KEY: torch.tensor([[0.30], [0.01], [-0.01]])}
    groups = torch.tensor([0, 0, 0])
    base = {**TERM_DEFAULTS["payoff"], "cost_per_side": 0.0, "flat_cost": 0.0}

    def pay(**kw):
        term = Term("payoff", None, 1.0, {**base, **kw})
        return -objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}, groups))[0].item()
    assert pay(relative="mean") == pytest.approx(0.0, abs=1e-6)
    assert pay(relative="median") == pytest.approx((0.29 + 0.0 - 0.02) / 3, abs=1e-6)
    # centred by the median: +0.29, 0, -0.02; the median |.| is 0.02, so k = 2 clips the jump to +0.04
    assert pay(relative="median", clip_mad=2.0) == pytest.approx((0.04 + 0.0 - 0.02) / 3, abs=1e-6)
    # robust: median centre (+0.29, 0, -0.02), clipped at 3 x 0.02 (+0.06, 0, -0.02), minus their mean 0.04 / 3
    m = 0.04 / 3
    assert pay(relative="robust") == pytest.approx(((0.06 - m) + (0.0 - m) + (-0.02 - m)) / 3, abs=1e-6)
    assert pay(relative="robust") == pytest.approx(0.0, abs=1e-6)    # zero-mean: an always-long book earns nothing
    with pytest.raises(ValueError, match="clip_mad needs relative"):
        pay(clip_mad=2.0)
    with pytest.raises(ValueError, match="relative must be"):
        pay(relative="rank")


def test_path_direction_scale_multiplies_penalty_and_flat():
    out = {"y_close_decision_logits": torch.tensor([[0.0, 0.0, 20.0], [20.0, 0.0, 0.0]])}
    y = {PATH_KEY: torch.full((2, 5), -0.01)}                       # a long never comes back: w = 1
    base = {**TERM_DEFAULTS["path_direction"], "flat_cost": 0.2}
    one, _ = objective_loss(Objective("d", ("x",), (Term("path_direction", None, 1.0, base),)), out, y,
                            TermContext({}, {}))
    scaled, _ = objective_loss(Objective("d", ("x",), (Term("path_direction", None, 1.0, {**base, "scale": 0.01}),)),
                               out, y, TermContext({}, {}))
    assert one.item() == pytest.approx((0.2 + 1.0) / 2, abs=1e-4) and scaled.item() == pytest.approx(one.item() * 0.01)


def test_decision_options_reach_the_objectives_and_unknown_terms_are_refused():
    from nig_timenet_torch.workflow.flat_run import branched_objectives
    from nig_timenet_torch.workflow.settings import TrainSettings
    t = TrainSettings(objectives="branched", decision_loss="payoff+path_direction",
                      decision_options={"payoff": {"bar": 5, "flat_cost": 0.0, "relative": True},
                                        "path_direction": {"scale": 0.0134, "flat_cost": 0.0, "weight": 0.5}})
    spec = branched_objectives(t, {}, 0.0008)
    assert spec["options"]["payoff_options"] == {"cost_per_side": 0.0008, "bar": 5, "flat_cost": 0.0,
                                                 "relative": True}
    objs = resolve_objectives(spec, ToyBranched(), resolve_targets(_cfg()))
    terms = {t.kind: t for t in dict((o.name, o) for o in objs)["decision"].terms}
    assert terms["path_direction"].weight == 0.5 and terms["path_direction"].options["scale"] == 0.0134
    with pytest.raises(ValueError, match="decision_options"):
        TrainSettings(objectives="branched", decision_loss="payoff", decision_options={"path_direction": {}})


# ------------------------------------------------- round 5: the coin's surprise, in units of its expected move

def test_risk_weight_is_mean_over_s_detached_and_clamped():
    from nig_timenet_torch.trainer.objectives import risk_weight
    pred = torch.log(torch.tensor([[1.0], [2.0], [4.0], [100.0]])).requires_grad_()
    w = risk_weight({"y_close_difficulty": pred}, "close")
    s = torch.tensor([1.0, 2.0, 4.0, 100.0])
    assert torch.allclose(w, (s.mean() / s).clamp(0.2, 5.0)) and not w.requires_grad
    with pytest.raises(KeyError, match="difficulty"):
        risk_weight({}, "close")


def test_label_options_change_the_label_of_the_nig_and_rank_terms_only_when_on():
    from nig_timenet_torch.trainer.objectives import _label
    y = {"y_close_reg": torch.tensor([[3.0], [1.0], [2.0], [6.0]])}
    out = {"y_close_difficulty": torch.log(torch.tensor([[1.0], [1.0], [1.0], [3.0]]))}
    ctx = TermContext({}, {}, torch.tensor([0, 0, 1, 1]))
    assert _label(y, "y_close_reg", out, Term("nig_mean", "close_reg"), ctx) is y["y_close_reg"]
    rel = _label(y, "y_close_reg", out, Term("nig_mean", "close_reg", 1.0, {"relative": True}), ctx)
    assert rel.reshape(-1).tolist() == [1.0, -1.0, -2.0, 2.0]
    both = _label(y, "y_close_reg", out, Term("rank_ic", "close_reg", 1.0, {"relative": True, "risk_scaled": True}),
                  ctx)
    w = torch.tensor([1.5, 1.5, 1.5, 0.5])                          # mean(s) = 1.5
    assert torch.allclose(both.reshape(-1), torch.tensor([1.0, -1.0, -2.0, 2.0]) * w)


def test_payoff_risk_scaled_sizes_each_position_by_the_risk_weight():
    out = {"y_close_decision_logits": torch.tensor([[20.0, 0.0, 0.0]] * 2),
           "y_close_difficulty": torch.log(torch.tensor([[1.0], [3.0]]))}
    y = {PATH_KEY: torch.tensor([[0.02], [0.06]])}
    term = Term("payoff", None, 1.0, {**TERM_DEFAULTS["payoff"], "cost_per_side": 0.0, "risk_scaled": True})
    loss, _ = objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}))
    assert loss.item() == pytest.approx(-(0.02 * 2.0 + 0.06 * (2.0 / 3.0)) / 2, abs=1e-6)


def test_target_options_reach_every_term_of_the_target_and_unknown_targets_are_refused():
    from nig_timenet_torch.workflow.flat_run import branched_objectives
    from nig_timenet_torch.workflow.settings import TrainSettings
    t = TrainSettings(objectives="branched", decision_loss="payoff",
                      target_options={"close": {"relative": True, "risk_scaled": True}})
    spec = branched_objectives(t, {"cross_section": "rank_ic"}, 0.0002)
    objs = {o.name: o for o in resolve_objectives(spec, ToyBranched(), resolve_targets(_cfg()))}
    for name in ("mean.close", "uncertainty.close", "confidence.close"):
        assert all(term.options["relative"] and term.options["risk_scaled"] for term in objs[name].terms)
    assert {term.kind for term in objs["mean.close"].terms} == {"nig_mean", "rank_ic"}
    assert not any(term.options.get("relative") for o in objs.values() if o.name.endswith(".high") for term in o.terms)
    bad = {**spec, "options": {**spec["options"], "target_options": {"volume": {"relative": True}}}}
    with pytest.raises(ValueError, match="unknown targets"):
        resolve_objectives(bad, ToyBranched(), resolve_targets(_cfg()))
    with pytest.raises(ValueError, match="target_options"):
        TrainSettings(objectives="branched", target_options={"close": True})


def test_trunk_joins_merge_an_objective_into_the_trunk_and_the_audit_accepts_its_gradient():
    """H23 (round 7): a tower that passes its gradient to the trunk is legal once its objective joins the trunk's."""
    model = ToyBranched(leak=True)                                  # the close mean tower reads h with its gradient
    tcfg = resolve_targets(_cfg())
    spec = {**BRANCHED, "options": {**BRANCHED["options"], "trunk_joins": ["mean.close"]}}
    objs = {o.name: o for o in resolve_objectives(spec, model, tcfg)}
    assert "mean.close" not in objs
    assert objs["trunk"].branch == ("trunk", "trunk_objective", "towers.mean.close", "heads.mean.close")
    assert [t.kind for t in objs["trunk"].terms] == ["own_task", "nig_mean"]
    x, y = _data()
    report = branch_audit(model, list(objs.values()), x, y, TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1}))
    assert report["objectives"]["trunk"]["towers.mean.close"] > 0
    # the same merged objective without the close mean's gradient in the trunk: the trunk gets only the difficulty's
    alone = Objective("trunk", objs["trunk"].branch, objs["trunk"].terms[:1])
    ctx = TermContext(tcfg, {"lambda_reg": 0.1, "lambda_calib": 0.1})
    assert not torch.allclose(*(torch.autograd.grad(objective_loss(o, model(x), y, ctx)[0],
                                                    model.trunk[1].weight)[0] for o in (objs["trunk"], alone)))


@pytest.mark.parametrize("joins", [["mean.volume"], ["trunk"], ["mean.close", "mean.close"]])
def test_trunk_joins_refuse_unknown_trunk_or_repeated_names(joins):
    spec = {**BRANCHED, "options": {**BRANCHED["options"], "trunk_joins": joins}}
    with pytest.raises(ValueError, match="trunk_joins"):
        resolve_objectives(spec, ToyBranched(), resolve_targets(_cfg()))


def test_trunk_joins_setting_reaches_the_preset_and_a_json_list_is_kept_as_a_tuple():
    from nig_timenet_torch.workflow.flat_run import branched_objectives
    from nig_timenet_torch.workflow.settings import TrainSettings
    t = TrainSettings(objectives="branched", trunk_joins=["decision"])
    assert t.trunk_joins == ("decision",)
    assert branched_objectives(t, {}, 0.0002)["options"]["trunk_joins"] == ("decision",)
    assert "trunk_joins" not in branched_objectives(TrainSettings(objectives="branched"), {}, 0.0002)["options"]
    with pytest.raises(ValueError, match="trunk_joins"):
        TrainSettings(objectives="branched", trunk_joins="decision")


def test_path_bar_trains_on_the_k_bar_move_in_the_stored_unit_then_relative():
    """H24 (round 8): path_bar k takes path_close[:, k - 1] x path_scale as the label, before relative / risk_scaled."""
    from nig_timenet_torch.trainer.objectives import _label
    y = {"y_close_reg": torch.tensor([[1.0], [2.0], [3.0], [4.0]]),
         PATH_KEY: torch.tensor([[0.01, 0.03], [0.02, 0.01], [0.0, -0.02], [0.01, 0.04]])}
    ctx = TermContext({}, {}, torch.tensor([0, 0, 1, 1]))
    five = _label(y, "y_close_reg", {}, Term("rank_ic", "close_reg", 1.0, {"path_bar": 2}), ctx)
    assert torch.allclose(five.reshape(-1), torch.tensor([3.0, 1.0, -2.0, 4.0]))
    rel = _label(y, "y_close_reg", {}, Term("nig_mean", "close_reg", 1.0, {"path_bar": 2, "relative": True}), ctx)
    assert torch.allclose(rel.reshape(-1), torch.tensor([1.0, -1.0, -3.0, 3.0]))
    with pytest.raises(ValueError, match="path_bar"):
        _label(y, "y_close_reg", {}, Term("rank_ic", "close_reg", 1.0, {"path_bar": 3}), ctx)
    with pytest.raises(ValueError, match="path_bar"):
        _label({"y_close_reg": y["y_close_reg"]}, "y_close_reg", {}, Term("rank_ic", "close_reg", 1.0,
                                                                         {"path_bar": 1}), ctx)


def _scaled_case():
    """Two timestamps where every coin moves by the market alone: 2 % up, then 4 % down; the coins' risks differ."""
    s = torch.tensor([[1.0], [2.0], [4.0], [1.0], [2.0], [4.0]])
    move = torch.tensor([0.02, 0.02, 0.02, -0.04, -0.04, -0.04])
    return s, move, TermContext({}, {}, torch.tensor([0, 0, 0, 1, 1, 1]))


def test_scaled_relative_label_is_centred_after_the_risk_weight():
    from nig_timenet_torch.trainer.objectives import SCALED, _label
    s, move, ctx = _scaled_case()
    out, y = {"y_close_difficulty": torch.log(s)}, {"y_close_reg": (move * s.reshape(-1))[:, None]}
    opt = {"relative": SCALED, "risk_scaled": True}
    # each coin moves by its own risk x the market: scaled, all are equal, nothing is left; the old order leaves a tilt
    assert _label(y, "y_close_reg", out, Term("nig_mean", "close_reg", 1.0, opt), ctx).abs().max() < 1e-6
    old = _label(y, "y_close_reg", out, Term("nig_mean", "close_reg", 1.0, {**opt, "relative": True}), ctx)
    assert old.abs().max() > 0.01
    with pytest.raises(ValueError, match="risk_scaled"):
        _label(y, "y_close_reg", out, Term("nig_mean", "close_reg", 1.0, {"relative": SCALED}), ctx)
    with pytest.raises(ValueError, match="relative"):
        _label(y, "y_close_reg", out, Term("nig_mean", "close_reg", 1.0, {"relative": "median"}), ctx)


def test_scaled_relative_payoff_pays_nothing_for_the_market():
    from nig_timenet_torch.trainer.objectives import SCALED
    s, move, ctx = _scaled_case()
    y = {PATH_KEY: (move * s.reshape(-1))[:, None]}
    logits = torch.tensor([[20.0, 0.0, 0.0]] * 6)                  # long everything
    out = {"y_close_decision_logits": logits, "y_close_difficulty": torch.log(s)}
    opt = {**TERM_DEFAULTS["payoff"], "cost_per_side": 0.0, "risk_scaled": True}

    def pay(rel):
        return -objective_loss(Objective("d", ("x",), (Term("payoff", None, 1.0, {**opt, "relative": rel}),)), out, y,
                               ctx)[0].item()

    assert pay(SCALED) == pytest.approx(0.0, abs=1e-7) and abs(pay(False)) > 1e-3
    with pytest.raises(ValueError, match="risk_scaled"):
        objective_loss(Objective("d", ("x",), (Term("payoff", None, 1.0, {**opt, "relative": SCALED,
                                                                         "risk_scaled": False}),)), out, y, ctx)


# ------------------------------------------------------------------ first_profit (owner 2026-12-17)

def test_first_profit_exits_at_the_first_bar_beyond_the_round_trip_else_at_the_last():
    from nig_timenet_torch.trainer.objectives import first_profit_payoffs
    rt = 0.0016
    path = torch.tensor([[0.001, 0.004, -0.02, 0.0, 0.0],      # long: bar 1 is too small, bar 2 pays 0.004
                         [-0.003, -0.001, 0.0, 0.001, -0.01],  # short: bar 1 pays 0.003; long never: bar 5 -0.01
                         [0.0, 0.0, 0.0, 0.0, 0.0]])           # nothing moves: both sides lose the round trip
    long_, short_ = first_profit_payoffs(path, rt, 0.0008)
    assert long_.tolist() == pytest.approx([0.004 - rt, -0.01 - rt, -rt])
    assert short_.tolist() == pytest.approx([0.02 - rt, 0.003 - rt, -rt])   # row 0: short exits at bar 3 (+0.02)


def test_first_profit_term_leaves_flat_out_unless_allowed():
    out = {"y_close_decision_logits": torch.tensor([[0.0, 0.0, 30.0], [0.0, 0.0, 30.0]])}   # the flat logit is huge
    y = {PATH_KEY: torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0], [-0.01, 0.0, 0.0, 0.0, 0.0]])}
    term = Term("first_profit", None, 1.0, dict(TERM_DEFAULTS["first_profit"]))
    loss, stats = objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}))
    # flat left out: p = (0.5, 0.5) on (long, short); row 0: long +0.0084, short exits at bar 5 at -0.0016
    assert loss.item() == pytest.approx(-((0.5 * 0.0084 + 0.5 * -0.0016) + (0.5 * -0.0016 + 0.5 * 0.0084)) / 2,
                                        abs=1e-6)
    assert stats["first_profit_share_long"].item() == pytest.approx(0.5)
    flat = Term("first_profit", None, 1.0, {**TERM_DEFAULTS["first_profit"], "allow_flat": True, "flat_cost": 0.001})
    loss_flat, _ = objective_loss(Objective("d", ("x",), (flat,)), out, y, TermContext({}, {}))
    assert loss_flat.item() == pytest.approx(0.001, abs=1e-5)                       # all flat: pays its cost


def test_first_profit_reaches_the_objectives_only_when_named():
    from nig_timenet_torch.workflow.flat_run import branched_objectives
    from nig_timenet_torch.workflow.settings import TrainSettings
    plain = branched_objectives(TrainSettings(objectives="branched"), {}, 0.0008)
    assert "first_profit_options" not in plain["options"]                # earlier configs stay byte-equal
    fp = branched_objectives(TrainSettings(objectives="branched", decision_loss="first_profit",
                                           decision_options={"first_profit": {"clip": 0.2}}), {}, 0.0008)
    assert fp["options"]["decision"] == {"first_profit": 1.0}
    assert fp["options"]["first_profit_options"] == {"cost_per_side": 0.0008, "clip": 0.2}


def test_first_passage_label_is_the_first_side_beyond_the_cost_and_skips_unresolved_rows():
    from nig_timenet_torch.trainer.objectives import first_passage_labels
    path = torch.tensor([[0.001, -0.004, 0.02, 0.0, 0.0],      # bar 1 too small, bar 2 down beyond: DOWN
                         [0.0005, 0.001, 0.003, -0.01, 0.0],   # bar 3 up beyond: UP (a later fall does not count)
                         [0.0005, -0.001, 0.0, 0.001, -0.0002]])  # never beyond: unresolved, sign at bar 5 down
    up, resolved = first_passage_labels(path, 0.0016)
    assert up.tolist() == [0.0, 1.0, 0.0] and resolved.tolist() == [True, True, False]
    out = {"y_close_decision_logits": torch.tensor([[0.0, 5.0, 9.0], [5.0, 0.0, 9.0], [5.0, 0.0, 9.0]])}
    term = Term("first_passage", None, 1.0, dict(TERM_DEFAULTS["first_passage"]))
    loss, stats = objective_loss(Objective("d", ("x",), (term,)), out, {PATH_KEY: path}, TermContext({}, {}))
    ce = torch.nn.functional.cross_entropy(torch.tensor([[0.0, 5.0]]), torch.tensor([1])).item()
    assert loss.item() == pytest.approx(ce, abs=1e-6)          # rows 0 and 1 right with margin 5; row 2 left out
    assert stats["first_passage_accuracy"].item() == 1.0
    assert stats["first_passage_resolved"].item() == pytest.approx(2 / 3)
    every = Term("first_passage", None, 1.0, {**TERM_DEFAULTS["first_passage"], "include_unresolved": True})
    loss_all, _ = objective_loss(Objective("d", ("x",), (every,)), out, {PATH_KEY: path}, TermContext({}, {}))
    assert loss_all.item() > loss.item()                       # row 2 (label down, called up) now counts


def test_path_direction_without_flat_grades_the_side_by_the_bar_it_comes_right():
    # owner 2026-12-17: right at bar 1 costs 0, right only at bar 5 costs 0.9, never 1.0; the flat logit is not read
    out = {"y_close_decision_logits": torch.tensor([[30.0, 0.0, 99.0], [30.0, 0.0, 99.0], [30.0, 0.0, 99.0]])}
    y = {PATH_KEY: torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0],          # long right at bar 1
                                 [0.0, 0.0, 0.0, 0.0, 0.01],          # long right only at bar 5
                                 [-0.01, -0.01, -0.01, -0.01, -0.01]])}  # long never right
    term = Term("path_direction", None, 1.0, {**TERM_DEFAULTS["path_direction"], "allow_flat": False})
    loss, _ = objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}))
    assert loss.item() == pytest.approx((0.0 + 0.9 + 1.0) / 3, abs=1e-4)


def test_first_passage_relative_reads_the_coin_against_its_timestamp_median_path():
    # two timestamps of 3 coins; in timestamp 0 every coin rises (the market), coin 0 least: relative = DOWN
    path = torch.tensor([[0.004, 0.004], [0.010, 0.010], [0.012, 0.012],
                         [-0.01, -0.01], [0.0, 0.0], [0.0, 0.0]])
    groups = torch.tensor([0, 0, 0, 1, 1, 1])
    out = {"y_close_decision_logits": torch.tensor([[0.0, 9.0, 0.0]] + [[9.0, 0.0, 0.0]] * 2 + [[0.0, 9.0, 0.0]]
                                                   + [[9.0, 0.0, 0.0]] * 2)}
    term = Term("first_passage", None, 1.0, {**TERM_DEFAULTS["first_passage"], "relative": True})
    _, stats = objective_loss(Objective("d", ("x",), (term,)), out, {PATH_KEY: path}, TermContext({}, {}, groups))
    # resolved rows: coin 0 (-0.006: down), coin 2 (+0.002: up), coin 3 (-0.01: down); coins 1, 4, 5 sit at the median
    assert stats["first_passage_resolved"].item() == pytest.approx(0.5)
    assert stats["first_passage_label_up"].item() == pytest.approx(1 / 3)
    assert stats["first_passage_accuracy"].item() == 1.0
    with pytest.raises(ValueError, match="whole-timestamp"):
        objective_loss(Objective("d", ("x",), (term,)), out, {PATH_KEY: path}, TermContext({}, {}))


def test_deep_side_label_is_the_side_the_price_travels_further():
    from nig_timenet_torch.trainer.objectives import deep_side_scores
    high = torch.tensor([[0.03, 0.0], [0.01, 0.05], [0.002, 0.0]])
    low = torch.tensor([[-0.01, 0.0], [-0.02, -0.03], [-0.01, 0.0]])
    one = deep_side_scores(high, low, 1)          # bar 1: +0.03 / -0.01 up; +0.01 / -0.02 down; +0.002 / -0.01 down
    assert (one > 0).tolist() == [True, False, False]
    assert (deep_side_scores(high, low, 2) > 0).tolist() == [True, True, False]    # row 1 over 2 bars: +0.05 / -0.03
    out = {"y_close_decision_logits": torch.tensor([[5.0, 0.0, 9.0], [0.0, 5.0, 9.0], [0.0, 5.0, 9.0]])}
    y = {"path_high": high, "path_low": low}
    term = Term("deep_side", None, 1.0, dict(TERM_DEFAULTS["deep_side"]))
    _, stats = objective_loss(Objective("d", ("x",), (term,)), out, y, TermContext({}, {}))
    assert stats["deep_side_accuracy"].item() == 1.0 and stats["deep_side_label_up"].item() == pytest.approx(1 / 3)
    with pytest.raises(KeyError, match="extremes"):
        objective_loss(Objective("d", ("x",), (term,)), out, {}, TermContext({}, {}))


def test_first_passage_vol_barrier_waits_for_a_move_of_k_trailing_sds():
    path = torch.tensor([[0.004, 0.02, 0.0, 0.0, 0.0],        # cost barrier: up at bar 1; vol barrier 0.01: up at bar 2
                         [0.004, -0.02, 0.0, 0.0, 0.0]])      # cost barrier: up at bar 1; vol barrier: DOWN at bar 2
    out = {"y_close_decision_logits": torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])}
    plain = Term("first_passage", None, 1.0, dict(TERM_DEFAULTS["first_passage"]))
    vol = Term("first_passage", None, 1.0, {**TERM_DEFAULTS["first_passage"], "vol_k": 2.0})
    y = {PATH_KEY: path, "trail_vol": torch.tensor([0.005, 0.005])}
    _, s_plain = objective_loss(Objective("d", ("x",), (plain,)), out, y, TermContext({}, {}))
    _, s_vol = objective_loss(Objective("d", ("x",), (vol,)), out, y, TermContext({}, {}))
    assert s_plain["first_passage_label_up"].item() == 1.0 and s_vol["first_passage_label_up"].item() == 0.5
    assert s_vol["first_passage_accuracy"].item() == 1.0
    with pytest.raises(KeyError, match="trail"):
        objective_loss(Objective("d", ("x",), (vol,)), out, {PATH_KEY: path}, TermContext({}, {}))
