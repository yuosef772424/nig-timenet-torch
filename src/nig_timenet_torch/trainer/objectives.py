"""PURPOSE: Branched training (owner 2026-12-06): OBJECTIVE_TERMS, the loss terms an objective sums; Objective, one
    loss that owns one branch (a set of the model's param groups); resolve_objectives and the "branched" preset.
TAGS: objectives, branches, branch per loss, isolation, detached outputs, decision head, payoff, path direction,
    trunk objective, owner isolation rule, trainer config objectives
PITFALLS: a term reads the outputs of OTHER branches detached (nig_mean detaches nu / alpha / beta, nig_uncertainty
    detaches mu): that is half of the isolation, the model's stop-gradients the other half, and the audit
    (trainer.branch_audit) checks the result; decision terms read ``y["path_close"]`` (raw returns, data path labels),
    never the scaled close label; the preset needs a model with per-target towers (model preset "branched").
    ``trunk_joins`` (H23) merges objectives into the trunk's, but their gradient reaches the trunk only if the model's
    tower lets it (``towers.<name>.trunk_grad`` > 0; one value for every target of the tower group, so join all of
    a group's targets, or the audit refuses the others); with trunk_grad 0 a join only renames, it changes nothing.

Config (trainer config top key ``objectives``, absent = today's training, byte-equal config):
``{"preset": "branched", "options": {...}}`` or ``{"list": [{"name", "branch": [groups], "terms": [{"kind",
"target"?, "weight"?, **options}]}]}``. Every objective owns its branch alone; the trainer sums the objectives and
does ONE backward: because no parameter is shared and every cross-branch read is detached, each objective's gradient
stays inside its branch (docs/plans/2026-12-06-modular-trainer.md section 3.0).

Decision terms (section 3.3 / 3.4 of the plan): the decision head gives logits (long, short, flat); p = softmax.
- ``payoff``: -(p_long (r - 2c) + p_short (-r - 2c) - p_flat flat_cost), r = path_close[:, bar - 1] clipped to
  +-``clip``: linear in the move, so a wrong call costs its size, not its square (no shrinking toward "say nothing");
  ``relative`` true (or "mean"): r minus its timestamp mean in the batch (a market-neutral payoff; needs whole
  timestamps); "median": minus the timestamp median, so a skewed tail does not shift every other coin's label (C1d).
  ``clip_mad`` k (with ``relative``): the centred r clipped to +-k x the timestamp's median |centred r|, so one coin's
  outsized move weighs at most k typical moves in the loss.
  "robust" (R3): median centre, clip at ``clip_mad`` (default 3) x the median |centred r|, then minus the mean of the
  clipped values: a winsorised mean centre, zero-mean in every timestamp (the median alone leaves the skew as a
  constant the head learns as "always long", R2) and bounded per coin.
- ``path_direction``: p_long w(k_long) + p_short w(k_short) + p_flat flat_cost, k_side = the first bar 1..K whose
  close is on the side's right side of the entry by more than ``threshold`` (default the round trip 2c), w = the
  owner's schedule (index k - 1; the last entry = never within K); ``reward`` rho > 0 sets w(1) = -rho |r_1|;
  ``scale`` multiplies every penalty and flat_cost (scale ~ the mean |move| puts the term on payoff's return units).
  Round 3 (docs/results/mx-real-4h-002.md): flat_cost 0.25 below the mean side penalty 0.41 makes flat optimal.
- ``first_profit`` (owner 2026-12-17): the side's net payoff under the exit rule "the first bar 1..K whose cumulative
  move is beyond ``threshold`` (default the round trip 2c), else bar K": -(p_long pay_long + p_short pay_short); the
  flat logit is left out unless ``allow_flat`` (then - p_flat flat_cost).
- ``first_passage`` (owner 2026-12-17, the label he meant): cross-entropy of (long, short) against the direction of the
  first bar 1..K whose cumulative |move| passes ``threshold`` (default 2c); rows that never pass are left out unless
  ``include_unresolved`` (then the sign at bar K). ``relative``: the path minus its timestamp's median path bar by bar
  (the coin's direction against the market's; needs whole-timestamp batches). ``vol_k``: the barrier is vol_k x the
  coin's trailing per-bar sd (``trail_vol``), at least ``threshold`` (VOLBARRIER).
- ``risk_scaled`` (payoff): each row's position is sized by w = mean(s) / s, s = exp(the trunk's predicted log
  difficulty of ``risk_target``), read detached: every trade carries the same expected risk, so a volatile coin is
  not worth more for being volatile (round 4: the head bought volatility, docs/results/mx-real-4h-003.md).

Label options of the NIG / rank / confidence terms (owner 2026-12-06, "lower the weight of what is easy to
predict"): ``path_bar`` k > 0 trains on the move over k bars, ``path_close[:, k - 1] x path_scale`` (H24, round 8;
path_scale 100 = the stored label's unit: y_close_reg is path_close[:, 0] x 100 on the 4 h artifact), before the
two options below; ``relative`` takes the label minus its timestamp mean (the market's move is not the coin's surprise);
``risk_scaled`` multiplies it by the same w (a move counts in units of the move the model expects for that row).
Both off = today's label, byte-equal. The preset sets them per target with ``target_options`` {t: {...}}.
"""

import math
from dataclasses import dataclass, field

import torch

from nig_timenet_torch.core.costs import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.core.label_time import EXTREME_KEYS, TRAIL_VOL_KEY
from nig_timenet_torch.core.registry import Contract, Registry
from nig_timenet_torch.model.cross_coin import group_index
from nig_timenet_torch.model.heads import head_spec
from nig_timenet_torch.model.modular.wta import EXPERT_KEY as WTA_EXPERT_KEY
from nig_timenet_torch.model.modular.wta import GATE_KEY as WTA_GATE_KEY
from nig_timenet_torch.model.modular.wta import NOISE_KEY as WTA_NOISE_KEY
from nig_timenet_torch.model.modular.wta import assign_wta
from nig_timenet_torch.trainer.cross_section_loss import group_correlation, group_ranks
from nig_timenet_torch.trainer.tasks import (
    TASK_REGISTRY,
    classification_task_loss,
    compute_confidence_calibration_loss,
    evidential_task_loss,
)

__all__ = ["OBJECTIVE_TERMS", "TERM_DEFAULTS", "PRESET_DEFAULTS", "Objective", "Term", "resolve_objectives",
           "objective_loss", "PATH_KEY", "DEFAULT_PATH_WEIGHTS", "TRUNK_GROUPS", "decision_probs", "path_penalties",
           "first_profit_payoffs", "first_passage_labels", "deep_side_scores"]

OBJECTIVE_TERMS = Registry("objective_term", Contract("objective_term", required_meta=("needs_target", "options")))

#: label key of the path labels (data TargetSettings.path_bars): (n, K) raw returns c_k / entry - 1
PATH_KEY = "path_close"
#: the owner-approved schedule for K = 5 (T-2): right at bar 1..5, then "never within K"
DEFAULT_PATH_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
#: the ``relative`` value that scales by risk first and demeans after (labels and payoff): no market left in the label
SCALED = "scaled"
#: the label options of the NIG / rank / confidence terms and their defaults (today's label)
LABEL_OPTIONS = {"relative": False, "risk_scaled": False, "risk_target": "close", "path_bar": 0, "path_scale": 100.0}
#: the clamp of the risk weight w = mean(s) / s (a row predicted 5 times calmer than the batch counts 5 times, no more)
RISK_WEIGHT_RANGE = (0.2, 5.0)
#: the payoff's winner-takes-all options (read only when the model has wta experts; plans/2026-12-10-noise-experts)
WTA_DEFAULTS = {"wta_cap_min": 0.10, "wta_cap_max": 0.40, "wta_noise_share": 0.10, "wta_gate_weight": 1.0,
                "wta_gate_prior": 0.5}
#: every option of a term and its default (filled into Term.options once, by ``_term``)
TERM_DEFAULTS = {
    "payoff": {"logits_key": None, "bar": 1, "clip": None, "cost_per_side": DEFAULT_COST_PER_SIDE,
               "flat_cost": DEFAULT_COST_PER_SIDE / 2, "relative": False, "risk_scaled": False,
               "risk_target": "close", "clip_mad": None, **WTA_DEFAULTS},
    "nig_mean": dict(LABEL_OPTIONS), "nig_uncertainty": dict(LABEL_OPTIONS), "rank_ic": dict(LABEL_OPTIONS),
    "confidence_calibration": dict(LABEL_OPTIONS),
    "path_direction": {"logits_key": None, "weights": DEFAULT_PATH_WEIGHTS, "threshold": None,
                       "cost_per_side": DEFAULT_COST_PER_SIDE, "flat_cost": 0.25, "reward": 0.0, "scale": 1.0,
                       "allow_flat": True},
    "first_profit": {"logits_key": None, "threshold": None, "cost_per_side": DEFAULT_COST_PER_SIDE,
                     "allow_flat": False, "flat_cost": 0.0, "clip": None},
    "first_passage": {"logits_key": None, "threshold": None, "cost_per_side": DEFAULT_COST_PER_SIDE,
                      "include_unresolved": False, "relative": False, "vol_k": None},
    "deep_side": {"logits_key": None, "bars": 1, "relative": False},
}
#: the "branched" preset's options and their defaults
PRESET_DEFAULTS = {"rank_ic_weight": 0.0, "nig_mean_weight": 1.0, "decision": {"payoff": 1.0}, "payoff_options": {},
                   "path_direction_options": {}, "first_profit_options": {}, "first_passage_options": {},
                   "deep_side_options": {},
                   "target_options": {}, "trunk_joins": ()}
#: the model param groups that form the trunk branch (only those the model has are used)
TRUNK_GROUPS = ("stem", "trunk", "regime", "router", "experts", "trunk_objective")


@dataclass(frozen=True)
class Term:
    kind: str
    target: str | None = None
    weight: float = 1.0
    options: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Objective:
    """One loss that owns ``branch`` (model param-group names) alone."""
    name: str
    branch: tuple[str, ...]
    terms: tuple[Term, ...]


@dataclass
class TermContext:
    targets_cfg: dict
    scheduled_vars: dict
    groups: torch.Tensor | None = None
    sample_weight: object = None


def _view(outputs: dict, keys: dict, detach: tuple[str, ...]) -> dict:
    """The outputs a term reads, with the named roles detached (other branches' outputs)."""
    return {**outputs, **{keys[r]: outputs[keys[r]].detach() for r in detach if r in keys}}


def _target(ctx: TermContext, name: str) -> dict:
    if name not in ctx.targets_cfg:
        raise KeyError(f"objective term reads target {name!r}, not in the trainer config {list(ctx.targets_cfg)}")
    return ctx.targets_cfg[name]


def risk_weight(outputs: dict, target: str) -> torch.Tensor:
    """(n,) w = mean(s) / s, s = exp(the trunk's predicted log difficulty of ``target``), detached, clamped."""
    key = head_spec("difficulty", target).output_keys["pred"]
    if key not in outputs:
        raise KeyError(f"risk_scaled reads {key!r}: the model has no difficulty trunk objective for {target!r} "
                       "(model trunk_objective.kind 'difficulty')")
    s = torch.exp(outputs[key].detach().to(torch.float32).reshape(-1))
    return (s.mean() / s).clamp(*RISK_WEIGHT_RANGE)


def _label(y: dict, key: str, outputs: dict, term: Term, ctx: TermContext) -> torch.Tensor:
    """The label a NIG / rank / confidence term trains on: as stored, or relative and / or risk scaled."""
    o = {**LABEL_OPTIONS, **term.options}       # a Term built by hand may leave its options empty
    lab = y[key]
    if o["path_bar"]:                           # H24: the move over path_bar bars instead of the stored 1-bar label
        bar = int(o["path_bar"])
        if PATH_KEY not in y or not 1 <= bar <= y[PATH_KEY].shape[1]:
            raise ValueError(f"term {term.kind!r} path_bar={bar} needs the data path labels {PATH_KEY!r} with at least "
                             f"{bar} bars (data TargetSettings.path_bars / data.path_labels)")
        lab = (y[PATH_KEY][:, bar - 1:bar] * float(o["path_scale"])).reshape(lab.shape).to(lab.dtype)
    if not (o["relative"] or o["risk_scaled"]):
        return lab
    v = lab.to(torch.float32).reshape(-1)
    if o["relative"] not in (False, True, SCALED):
        raise ValueError(f"label relative must be false, true or {SCALED!r}, got {o['relative']!r}")
    if o["relative"] == SCALED and not o["risk_scaled"]:
        raise ValueError(f"label relative={SCALED!r} needs risk_scaled (it demeans the scaled move)")
    if o["relative"]:
        if ctx.groups is None:
            raise ValueError(f"term {term.kind!r} relative=True needs whole-timestamp batches "
                             "(SplitSettings.cross_section)")
        if o["relative"] == SCALED:
            w = risk_weight(outputs, o["risk_target"])
            return _scaled_relative(v, w, ctx.groups).reshape(lab.shape).to(lab.dtype)
        v = v - _group_mean(v, ctx.groups)
    if o["risk_scaled"]:
        v = v * risk_weight(outputs, o["risk_target"])
    return v.reshape(lab.shape).to(lab.dtype)


def _scaled_relative(v: torch.Tensor, w: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """w * v less its timestamp mean: scale first, then demean. The other order leaves (w - mean w) * market in the
    label, which pays low volatility when the market falls and charges it when it rises (blind audit 2026-12-22)."""
    s = v * w
    return s - _group_mean(s, groups)


def _nig(detach: tuple[str, ...]):
    def fn(outputs, y, term: Term, ctx: TermContext):
        tcfg = {**_target(ctx, term.target), "use_calibration_loss": False}
        view = _view(outputs, tcfg["output_keys"], detach)
        return evidential_task_loss(_label(y, tcfg["true_key"], outputs, term, ctx), view, tcfg,
                                    ctx.scheduled_vars, sample_weight=ctx.sample_weight)
    return fn


def _confidence(outputs, y, term: Term, ctx: TermContext):
    tcfg = _target(ctx, term.target)
    keys = tcfg["output_keys"]
    loss = compute_confidence_calibration_loss(_label(y, tcfg["true_key"], outputs, term, ctx),
                                               outputs[keys["mu"]].detach(),
                                               outputs[keys["confidence"]], sample_weight=ctx.sample_weight)
    return loss, {}


def _classification(outputs, y, term: Term, ctx: TermContext):
    tcfg = _target(ctx, term.target)
    return classification_task_loss(y[tcfg["true_key"]], outputs, tcfg, ctx.scheduled_vars,
                                    sample_weight=ctx.sample_weight)


def _rank_term(outputs, y, term: Term, ctx: TermContext):
    if ctx.groups is None:
        raise ValueError("objective term 'rank_ic' needs whole-timestamp batches (SplitSettings.cross_section)")
    tcfg = _target(ctx, term.target)
    mu = outputs[tcfg["output_keys"]["mu"]].reshape(-1).to(torch.float32)
    lab = _label(y, tcfg["true_key"], outputs, term, ctx).reshape(-1).to(torch.float32)
    ic = group_correlation(mu, group_ranks(lab, ctx.groups), ctx.groups)
    return 1.0 - ic, {"rank_ic": ic.detach()}


def _task(outputs, y, term: Term, ctx: TermContext):
    """Any TASK_REGISTRY loss of a config target as it is (the trunk's difficulty objective, an auxiliary head)."""
    tcfg = _target(ctx, term.target)
    fn = TASK_REGISTRY[tcfg["task_type"]]["fn"]
    return fn(y[tcfg["true_key"]], outputs, tcfg, ctx.scheduled_vars, sample_weight=ctx.sample_weight)


def decision_probs(outputs: dict, term: Term) -> torch.Tensor:
    """(n, 3) softmax of the decision logits (long, short, flat)."""
    key = term.options["logits_key"] or head_spec("decision", "close").output_keys["logits"]
    if key not in outputs:
        raise KeyError(f"decision term {term.kind!r} reads {key!r}: the model has no decision head (model "
                       "HeadSettings.decision)")
    logits = outputs[key].to(torch.float32)
    return torch.softmax(logits.reshape(-1, 3), dim=-1)


def _path(y: dict, term: Term) -> torch.Tensor:
    if PATH_KEY not in y:
        raise KeyError(f"decision term {term.kind!r} needs the path labels y[{PATH_KEY!r}] (data "
                       "TargetSettings.path_bars > 0)")
    return y[PATH_KEY].to(torch.float32).reshape(len(y[PATH_KEY]), -1)


def _cost(term: Term) -> float:
    return float(term.options["cost_per_side"])


def _payoff_move(outputs, y, term: Term, ctx: TermContext) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(the move the payoff grades, (n,), after clip / centring; the risk weight w or None)."""
    path = _path(y, term)
    bar = int(term.options["bar"])
    r = path[:, bar - 1]
    clip = term.options["clip"]
    if clip is not None:
        r = r.clamp(-float(clip), float(clip))
    rel = term.options["relative"]
    if rel not in (False, True, "mean", "median", "robust", SCALED):
        raise ValueError(f"payoff relative must be false, true / 'mean', 'median', 'robust' or {SCALED!r}, got {rel!r}")
    if rel == SCALED:
        if not term.options["risk_scaled"] or term.options["clip_mad"] is not None or ctx.groups is None:
            raise ValueError(f"payoff relative={SCALED!r} needs risk_scaled, whole-timestamp batches and no clip_mad")
        w = risk_weight(outputs, term.options["risk_target"])
        return _scaled_relative(r, w, ctx.groups) / w, w      # _pay multiplies by w: the graded move is w r - mean(w r)
    if term.options.get("clip_mad") is not None and not rel:
        raise ValueError("payoff clip_mad needs relative (it clips the centred move)")
    if rel:
        if ctx.groups is None:
            raise ValueError("payoff relative=True needs whole-timestamp batches (SplitSettings.cross_section)")
        r = r - (_group_median(r, ctx.groups) if rel in ("median", "robust") else _group_mean(r, ctx.groups))
        k = term.options.get("clip_mad")
        if k is None and rel == "robust":
            k = 3.0
        if k is not None:
            lim = float(k) * _group_median(r.abs(), ctx.groups)
            r = torch.maximum(torch.minimum(r, lim), -lim)
        if rel == "robust":
            r = r - _group_mean(r, ctx.groups)
    w = risk_weight(outputs, term.options["risk_target"]) if term.options["risk_scaled"] else None
    return r, w


def _pay(p: torch.Tensor, r: torch.Tensor, w: torch.Tensor | None, term: Term) -> torch.Tensor:
    """Per row (and expert): the expected payoff of the decision probabilities ``p`` (..., 3) on the move ``r``."""
    rt = 2.0 * _cost(term)
    flat = float(term.options["flat_cost"])
    r = r.reshape(r.shape + (1,) * (p.dim() - 2))
    side = p[..., 0] * (r - rt) + p[..., 1] * (-r - rt)
    if w is not None:
        side = side * w.reshape(w.shape + (1,) * (p.dim() - 2))
    return side - p[..., 2] * flat


def _payoff(outputs, y, term: Term, ctx: TermContext):
    r, w = _payoff_move(outputs, y, term, ctx)
    if WTA_EXPERT_KEY in outputs:
        return _payoff_wta(outputs, r, w, term)
    p = decision_probs(outputs, term)
    pay = _pay(p, r, w, term)
    return -pay.mean(), {"share_flat": p[:, 2].mean().detach(), "mean_pay": pay.mean().detach()}


def _payoff_wta(outputs, r, w, term: Term):
    """Winner-takes-all (model wta.n_experts > 0): every expert's payoff on every row, the row's ONE expert by
    ``assign_wta`` on fit = the payoff standardised over the batch + ``wta_gate_prior`` x the gate's log-probability
    (detached; hard EM of a mixture of experts: without the prior the experts split the rows by their OUTCOME, which
    no gate can predict, tests/model/modular/test_wta.py), within the capacity band; the ``wta_noise_share`` rows
    whose best standardised payoff is the lowest go to the noise expert, when the model has one. The loss is the
    assigned experts' payoff only, plus the gate's cross-entropy against the assignment (``wta_gate_weight``)."""
    o = term.options
    experts = outputs[WTA_EXPERT_KEY].to(torch.float32)
    k = experts.shape[1]
    has_noise = WTA_NOISE_KEY in outputs
    if has_noise:
        experts = torch.cat([experts, outputs[WTA_NOISE_KEY].to(torch.float32)[:, None]], dim=1)
    pay = _pay(torch.softmax(experts, dim=-1), r, w, term)                       # (n, K [+ 1])
    gate = outputs[WTA_GATE_KEY].to(torch.float32)
    real = pay[:, :k].detach()
    z = (real - real.mean()) / real.std().clamp_min(1e-12)
    fit = z + float(o["wta_gate_prior"]) * torch.log_softmax(gate[:, :k].detach(), dim=-1)
    a = assign_wta(fit, float(o["wta_cap_min"]), float(o["wta_cap_max"]),
                   float(o["wta_noise_share"]) if has_noise else 0.0, noise_fit=z)
    taken = pay.gather(1, a[:, None]).squeeze(1)
    ce = torch.nn.functional.cross_entropy(gate, a)
    shares = torch.bincount(a, minlength=gate.shape[1]).to(torch.float32) / len(a)
    stats = {"mean_pay": taken.mean().detach(), "gate_ce": ce.detach(),
             "gate_acc": (gate.argmax(dim=1) == a).to(torch.float32).mean().detach(),
             "share_max": shares[:k].max(), "share_min": shares[:k].min()}
    if has_noise:
        stats["share_noise"] = shares[k]
    return -taken.mean() + float(o["wta_gate_weight"]) * ce, stats


def _group_median(v: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Per row: the median of ``v`` over the rows of its group (the mean of the two middle values of an even group);
    no host sync."""
    inv, counts = group_index(groups.reshape(-1))
    order = torch.argsort(v.detach(), stable=True)
    order = order[torch.argsort(inv[order], stable=True)]       # by group, ascending value within each group
    start = torch.cumsum(counts, 0) - counts
    lo = start + (counts - 1).clamp_min(0) // 2
    hi = start + counts // 2
    n = len(v)
    sv = v[order]
    med = (sv[lo.clamp_max(n - 1)] + sv[hi.clamp_max(n - 1)]) / 2
    return med[inv]


def _group_mean(v: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """Per row: the mean of ``v`` over the rows of its group."""
    inv, counts = group_index(groups.reshape(-1))            # no host sync
    tot = torch.zeros(len(counts), dtype=v.dtype, device=v.device).index_add(0, inv, v)   # out of place: vmap-safe
    return (tot / counts.clamp_min(1).to(v.dtype))[inv]


def path_penalties(path: torch.Tensor, weights, threshold: float, reward: float = 0.0
                   ) -> tuple[torch.Tensor, torch.Tensor]:
    """(penalty of a long, penalty of a short) per row: w at the first bar whose close is beyond ``threshold`` on the
    side's right side of the entry (``weights[k - 1]``), ``weights[K]`` when no bar 1..K is."""
    k_bars = path.shape[1]
    w = torch.as_tensor(list(weights), dtype=path.dtype, device=path.device)
    if len(w) != k_bars + 1:
        raise ValueError(f"path weights need K + 1 = {k_bars + 1} entries (bars 1..K, then never), got {len(w)}")

    def side(ok: torch.Tensor) -> torch.Tensor:
        first = torch.where(ok.any(dim=1), ok.to(torch.int64).argmax(dim=1), torch.full_like(ok[:, 0], k_bars,
                                                                                             dtype=torch.int64))
        pen = w[first]
        if reward > 0:
            pen = torch.where(first == 0, -reward * path[:, 0].abs(), pen)
        return pen

    return side(path > threshold), side(-path > threshold)


def _path_direction(outputs, y, term: Term, ctx: TermContext):
    """``allow_flat`` false (owner 2026-12-17, no "do not enter" yet): p = softmax over (long, short) only."""
    o = term.options
    if o["allow_flat"]:
        p = decision_probs(outputs, term)
    else:
        key = o["logits_key"] or head_spec("decision", "close").output_keys["logits"]
        two = torch.softmax(outputs[key].to(torch.float32).reshape(-1, 3)[:, :2], dim=-1)
        p = torch.cat([two, torch.zeros_like(two[:, :1])], dim=1)
    path = _path(y, term)
    threshold = 2.0 * _cost(term) if o["threshold"] is None else float(o["threshold"])
    pen_long, pen_short = path_penalties(path, o["weights"], threshold, float(o["reward"]))
    flat = float(o["flat_cost"])
    per = (p[:, 0] * pen_long + p[:, 1] * pen_short + p[:, 2] * flat) * float(o["scale"])
    return per.mean(), {"share_flat": p[:, 2].mean().detach(), "share_long": p[:, 0].mean().detach()}


def first_profit_payoffs(path: torch.Tensor, threshold: float, cost_per_side: float
                         ) -> tuple[torch.Tensor, torch.Tensor]:
    """(net payoff of a long, of a short) per row under the owner's exit rule (2026-12-17): walk bars 1..K of the
    path (cumulative move from the entry); exit at the FIRST bar whose move on the side's right side is beyond
    ``threshold`` (default the round trip: a small move is ignored and the next bar is read), else at bar K whatever
    the move; the payoff is that move minus the round trip 2c."""
    rt = 2.0 * float(cost_per_side)
    k_bars = path.shape[1]

    def side(m: torch.Tensor) -> torch.Tensor:
        ok = m > threshold
        first = torch.where(ok.any(dim=1), ok.to(torch.int64).argmax(dim=1),
                            torch.full_like(ok[:, 0], k_bars - 1, dtype=torch.int64))
        return m.gather(1, first[:, None]).squeeze(1) - rt

    return side(path), side(-path)


def _first_profit(outputs, y, term: Term, ctx: TermContext):
    """-(p_long pay_long + p_short pay_short - p_flat flat_cost); with ``allow_flat`` false (the owner's first round)
    the flat logit is left out: p = softmax over (long, short)."""
    o = term.options
    path = _path(y, term)
    if o["clip"] is not None:
        path = path.clamp(-float(o["clip"]), float(o["clip"]))
    threshold = 2.0 * _cost(term) if o["threshold"] is None else float(o["threshold"])
    pay_long, pay_short = first_profit_payoffs(path, threshold, _cost(term))
    if o["allow_flat"]:
        p = decision_probs(outputs, term)
        per = p[:, 0] * pay_long + p[:, 1] * pay_short - p[:, 2] * float(o["flat_cost"])
    else:
        key = o["logits_key"] or head_spec("decision", "close").output_keys["logits"]
        p = torch.softmax(outputs[key].to(torch.float32).reshape(-1, 3)[:, :2], dim=-1)
        per = p[:, 0] * pay_long + p[:, 1] * pay_short
    return -per.mean(), {"share_long": p[:, 0].mean().detach(), "mean_pay": per.mean().detach()}


def first_passage_labels(path: torch.Tensor, threshold) -> tuple[torch.Tensor, torch.Tensor]:
    """(up, resolved) per row (owner 2026-12-17): walk bars 1..K of the cumulative move from the entry; the FIRST bar
    whose |move| is beyond ``threshold`` names the direction (up = 1 if that move is up, else 0): a small move is
    ignored and the next bar is read. A row with no such bar is unresolved; its ``up`` is the sign of the move at
    bar K (used only with ``include_unresolved``)."""
    ok = path.abs() > threshold          # threshold: a number or a (n, 1) per-row barrier
    resolved = ok.any(dim=1)
    first = torch.where(resolved, ok.to(torch.int64).argmax(dim=1),
                        torch.full_like(ok[:, 0], path.shape[1] - 1, dtype=torch.int64))
    up = (path.gather(1, first[:, None]).squeeze(1) > 0).to(path.dtype)
    return up, resolved


def _first_passage(outputs, y, term: Term, ctx: TermContext):
    """Cross-entropy of the decision head's (long, short) logits against the first-passage direction (the flat logit
    is not read); rows with no passage within K bars are left out unless ``include_unresolved``."""
    o = term.options
    path = _path(y, term)
    if o["relative"]:          # DIR round 2: the coin's path against its timestamp's median path, bar by bar
        if ctx.groups is None:
            raise ValueError("first_passage relative needs whole-timestamp batches (SplitSettings.cross_section)")
        path = path - torch.stack([_group_median(path[:, k], ctx.groups) for k in range(path.shape[1])], dim=1)
    threshold = 2.0 * _cost(term) if o["threshold"] is None else float(o["threshold"])
    if o["vol_k"] is not None:      # VOLBARRIER: a barrier of vol_k x the coin's trailing per-bar sd (>= the cost)
        if TRAIL_VOL_KEY not in y:
            raise KeyError(f"first_passage vol_k needs y[{TRAIL_VOL_KEY!r}] (data.path_labels --trail W)")
        vol = y[TRAIL_VOL_KEY].to(torch.float32).reshape(-1, 1)
        threshold = torch.clamp_min(float(o["vol_k"]) * vol, threshold)
    up, resolved = first_passage_labels(path, threshold)
    key = o["logits_key"] or head_spec("decision", "close").output_keys["logits"]
    logits = outputs[key].to(torch.float32).reshape(-1, 3)[:, :2]
    target = (1 - up).to(torch.int64)                     # class 0 = long (up), 1 = short (down)
    per = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    w = torch.ones_like(per) if o["include_unresolved"] else resolved.to(per.dtype)
    loss = (per * w).sum() / w.sum().clamp_min(1.0)
    hit = ((logits[:, 0] > logits[:, 1]).to(per.dtype) == up).to(per.dtype)
    return loss, {"ce": loss.detach(), "resolved": resolved.to(per.dtype).mean().detach(),
                  "label_up": (up * w).sum().detach()
                  / w.sum().clamp_min(1.0), "accuracy": ((hit * w).sum() / w.sum().clamp_min(1.0)).detach()}


def deep_side_scores(high: torch.Tensor, low: torch.Tensor, bars: int) -> torch.Tensor:
    """Per row: log(1 + the highest high of bars 1..``bars`` against the entry) + log(1 + the lowest low): > 0 when
    the price went further up than down (a shooting-star side), < 0 when further down (a hammer side)."""
    hi = high[:, :bars].max(dim=1).values
    lo = low[:, :bars].min(dim=1).values
    return torch.log1p(hi) + torch.log1p(lo.clamp_min(-0.999999))


def _deep_side(outputs, y, term: Term, ctx: TermContext):
    """Cross-entropy of the decision head's (long, short) logits against the deep side (owner 2026-12-17: the side
    the price travels further, whatever the close does); ``relative``: the deep score minus its timestamp median."""
    o = term.options
    for key in EXTREME_KEYS:
        if key not in y:
            raise KeyError(f"deep_side needs y[{key!r}] (data.path_labels --extremes)")
    deep = deep_side_scores(y["path_high"].to(torch.float32), y["path_low"].to(torch.float32), int(o["bars"]))
    if o["relative"]:
        if ctx.groups is None:
            raise ValueError("deep_side relative needs whole-timestamp batches (SplitSettings.cross_section)")
        deep = deep - _group_median(deep, ctx.groups)
    up = (deep > 0).to(torch.float32)
    key = o["logits_key"] or head_spec("decision", "close").output_keys["logits"]
    logits = outputs[key].to(torch.float32).reshape(-1, 3)[:, :2]
    loss = torch.nn.functional.cross_entropy(logits, (1 - up).to(torch.int64))
    acc = ((logits[:, 0] > logits[:, 1]).to(torch.float32) == up).to(torch.float32).mean()
    return loss, {"ce": loss.detach(), "label_up": up.mean().detach(), "accuracy": acc.detach()}


OBJECTIVE_TERMS.register("nig_mean", _nig(("nu", "alpha", "beta", "confidence")), version=1, needs_target=True,
                         options=tuple(LABEL_OPTIONS),
                         doc="the NIG loss as a loss of the mean: the evidence is read detached")
OBJECTIVE_TERMS.register("nig_uncertainty", _nig(("mu", "confidence")), version=1, needs_target=True,
                         options=tuple(LABEL_OPTIONS),
                         doc="the NIG loss as a loss of the evidence (nu, alpha, beta): the mean is read detached")
OBJECTIVE_TERMS.register("confidence_calibration", _confidence, version=1, needs_target=True,
                         options=tuple(LABEL_OPTIONS),
                         doc="the confidence calibration loss (the mean read detached; the head detaches the evidence)")
OBJECTIVE_TERMS.register("class_bce", _classification, version=1, needs_target=True, options=(),
                         doc="the binary classification loss of a class target")
OBJECTIVE_TERMS.register("rank_ic", _rank_term, version=1, needs_target=True, options=tuple(LABEL_OPTIONS),
                         doc="1 - the rank IC inside each timestamp of a NIG target's mean (needs the group channel)")
OBJECTIVE_TERMS.register("own_task", _task, version=1, needs_target=True, options=(),
                         doc="the target's own TASK_REGISTRY loss (trunk difficulty, auxiliary heads)")
OBJECTIVE_TERMS.register("payoff", _payoff, version=1, needs_target=False,
                         options=("logits_key", "bar", "clip", "cost_per_side", "flat_cost", "relative",
                                  "risk_scaled", "risk_target", "clip_mad", *WTA_DEFAULTS),
                         doc="the decision's expected payoff net of the round trip (linear in the move)")
OBJECTIVE_TERMS.register("path_direction", _path_direction, version=1, needs_target=False,
                         options=("logits_key", "weights", "threshold", "cost_per_side", "flat_cost", "reward",
                                  "scale", "allow_flat"),
                         doc="the owner's path-aware direction loss: the later the price comes back, the larger")
OBJECTIVE_TERMS.register("first_profit", _first_profit, version=1, needs_target=False,
                         options=("logits_key", "threshold", "cost_per_side", "allow_flat", "flat_cost", "clip"),
                         doc="the owner's exit rule: the net move at the first bar beyond the round trip, else bar K")
OBJECTIVE_TERMS.register("deep_side", _deep_side, version=1, needs_target=False,
                         options=("logits_key", "bars", "relative"),
                         doc="the owner's deep side: the side the price travels further (shooting star / hammer)")
OBJECTIVE_TERMS.register("first_passage", _first_passage, version=1, needs_target=False,
                         options=("logits_key", "threshold", "cost_per_side", "include_unresolved", "relative",
                                  "vol_k"),
                         doc="the owner's direction label: the side the cumulative move passes first beyond the cost")


def objective_loss(obj: Objective, outputs: dict, y: dict, ctx: TermContext) -> tuple[torch.Tensor, dict]:
    """The weighted sum of the objective's terms and their stats ``<term>_<stat>``."""
    total, stats = None, {}
    for i, term in enumerate(obj.terms):
        loss, st = OBJECTIVE_TERMS.get(term.kind)(outputs, y, term, ctx)
        loss = loss.to(torch.float32) * float(term.weight)
        total = loss if total is None else total + loss
        tag = term.kind if sum(t.kind == term.kind for t in obj.terms) == 1 else f"{term.kind}{i}"
        stats.update({f"{tag}_{k}": torch.as_tensor(v, dtype=torch.float32) for k, v in st.items()})
    return total, stats


# --------------------------------------------------------------------------------------------- config resolution

def _term(d: dict) -> Term:
    d = dict(d)
    kind = d.pop("kind")
    entry = OBJECTIVE_TERMS.entry(kind)
    target, weight = d.pop("target", None), float(d.pop("weight", 1.0))
    if entry.meta["needs_target"] and target is None:
        raise ValueError(f"objective term {kind!r} needs a 'target'")
    bad = [k for k in d if k not in entry.meta["options"]]
    if bad:
        raise ValueError(f"objective term {kind!r}: unknown option(s) {bad}; known {list(entry.meta['options'])}")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError(f"objective term {kind!r}: weight must be finite and >= 0, got {weight}")
    defaults = TERM_DEFAULTS[kind] if kind in TERM_DEFAULTS else {}
    return Term(kind, target, weight, {**defaults, **d})


def _check_disjoint(objectives: list[Objective], groups: dict) -> None:
    owner: dict[str, str] = {}
    for o in objectives:
        if not o.branch:
            raise ValueError(f"objective {o.name!r} owns no parameter group of the model")
        for g in o.branch:
            if g not in groups:
                raise ValueError(f"objective {o.name!r}: unknown parameter group {g!r}; the model has {list(groups)}")
            if g in owner:
                raise ValueError(f"parameter group {g!r} is owned by objectives {owner[g]!r} and {o.name!r}: each "
                                 "loss must own its branch alone (owner 2026-12-06)")
            owner[g] = o.name


#: the role name of a NIG target's confidence output (HeadSpec output_keys)
CONFIDENCE_ROLE = "confidence"


def _nig_objectives(name, t, c, have, options, rank_w):
    given = options["target_options"]
    lab = dict(given[t]) if t in given else {}              # one label for every term of the target (mean, evidence)
    mean_terms = [Term("nig_mean", name, float(options["nig_mean_weight"]), lab)]
    if rank_w > 0:
        mean_terms.append(Term("rank_ic", name, rank_w, lab))
    objs = [Objective(f"mean.{t}", have(f"towers.mean.{t}", f"heads.mean.{t}"), tuple(mean_terms)),
            Objective(f"uncertainty.{t}", have(f"towers.uncertainty.{t}", f"heads.evidence.{t}"),
                      (Term("nig_uncertainty", name, 1.0, lab),))]
    if CONFIDENCE_ROLE in c["output_keys"]:
        objs.append(Objective(f"confidence.{t}", have(f"towers.confidence.{t}", f"heads.confidence.{t}"),
                              (Term("confidence_calibration", name, 1.0, lab),)))
    return objs


def _class_objectives(name, t, c, have, options, rank_w):
    branch = have(f"towers.classification.{t}", f"heads.classification.{t}")
    return [Objective(f"classification.{t}", branch, (Term("class_bce", name),))]


def _trunk_objectives(name, t, c, have, options, rank_w):
    return [Objective("trunk", have(*TRUNK_GROUPS), (Term("own_task", name),))]


#: task type of a config target -> its objectives in the "branched" preset (other task types get none)
_PRESET_BY_TASK = {"evidential": _nig_objectives, "classification": _class_objectives,
                   "difficulty": _trunk_objectives}


def _branched_preset(model, targets_cfg: dict, options: dict) -> list[Objective]:
    """Every NIG target t: mean.t (nig_mean [+ rank_ic]), uncertainty.t, confidence.t; every class target:
    classification.t; the trunk (its own objective, the model's difficulty head); the decision head."""
    groups = model.param_groups()
    have = lambda *names: tuple(n for n in names if n in groups)   # noqa: E731
    rank_w = float(options["rank_ic_weight"])
    objs: list[Objective] = []
    for name, c in targets_cfg.items():
        build = _PRESET_BY_TASK.get(c["task_type"])
        if build is not None:
            objs += build(name, name.rsplit("_", 1)[0], c, have, options, rank_w)
    if "towers.decision" in groups or "heads.decision" in groups:
        terms = [_term({"kind": kind, "weight": w, **options[f"{kind}_options"]})
                 for kind, w in options["decision"].items()]
        objs.append(Objective("decision", have("towers.decision", "heads.decision"), tuple(terms)))
    return _join_trunk(objs, tuple(options["trunk_joins"]))


def _join_trunk(objs: list[Objective], joins: tuple) -> list[Objective]:
    """H23 (round 7): the named objectives are merged into the trunk's: one objective "trunk" that owns the trunk
    groups and their branches, its loss the sum of their terms. So their gradient reaches the trunk as well; every other
    branch stays isolated (the audit checks it against the merged objective)."""
    if not joins:
        return objs
    by_name = {o.name: o for o in objs}
    bad = [n for n in joins if n not in by_name or n == "trunk"]
    if bad or "trunk" not in by_name or len(set(joins)) != len(joins):
        raise ValueError(f"objectives preset trunk_joins: distinct objective names other than 'trunk' of a model "
                         f"with a trunk objective, got {list(joins)}; the preset has {list(by_name)}")
    parts = [by_name["trunk"], *(by_name[n] for n in joins)]
    trunk = Objective("trunk", tuple(g for o in parts for g in o.branch), tuple(t for o in parts for t in o.terms))
    return [trunk if o.name == "trunk" else o for o in objs if o.name not in joins]


PRESETS = {"branched": _branched_preset}


def resolve_objectives(cfg: dict, model, targets_cfg: dict) -> list[Objective]:
    """The trainer config's ``objectives`` section against the model: a preset or an explicit list; checked: known
    term kinds and options, known param groups, every group owned by at most one objective."""
    if set(cfg) - {"preset", "options", "list"} or ("preset" in cfg) == ("list" in cfg):
        raise ValueError(f"trainer config 'objectives' needs exactly one of 'preset' / 'list' (+ 'options' with a "
                         f"preset), got keys {sorted(cfg)}")
    if not hasattr(model, "param_groups"):
        raise TypeError("branched training needs a model with param_groups() (the modular model)")
    groups = model.param_groups()
    if "preset" in cfg:
        if cfg["preset"] not in PRESETS:
            raise ValueError(f"unknown objectives preset {cfg['preset']!r}; known {list(PRESETS)}")
        given = dict(cfg["options"]) if "options" in cfg else {}
        bad = [k for k in given if k not in PRESET_DEFAULTS]
        if bad:
            raise ValueError(f"objectives preset options: unknown {bad}; known {list(PRESET_DEFAULTS)}")
        options = {**PRESET_DEFAULTS, **given}
        unknown = sorted(set(options["target_options"]) - {n.rsplit("_", 1)[0] for n in targets_cfg})
        if unknown:
            raise ValueError(f"objectives preset target_options: unknown targets {unknown}")
        objectives = PRESETS[cfg["preset"]](model, targets_cfg, options)
        # validates the term options of a preset as well, and fills their defaults
        objectives = [Objective(o.name, o.branch, tuple(
            _term({"kind": t.kind, **({"target": t.target} if t.target else {}), "weight": t.weight, **t.options})
            for t in o.terms)) for o in objectives]
    else:
        objectives = [Objective(str(d["name"]), tuple(d["branch"]), tuple(_term(t) for t in d["terms"]))
                      for d in cfg["list"]]
    names = [o.name for o in objectives]
    if len(set(names)) != len(names):
        raise ValueError(f"objective names must be distinct, got {names}")
    _check_disjoint(objectives, groups)
    return objectives
