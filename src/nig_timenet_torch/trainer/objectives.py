"""PURPOSE: Branched training (owner 2026-12-06): OBJECTIVE_TERMS, the loss terms an objective sums; Objective, one
    loss that owns one branch (a set of the model's param groups); resolve_objectives and the "branched" preset.
TAGS: objectives, branches, branch per loss, isolation, detached outputs, decision head, payoff, path direction,
    trunk objective, owner isolation rule, trainer config objectives
PITFALLS: a term reads the outputs of OTHER branches detached (nig_mean detaches nu / alpha / beta, nig_uncertainty
    detaches mu): that is half of the isolation, the model's stop-gradients the other half, and the audit
    (trainer.branch_audit) checks the result; decision terms read ``y["path_close"]`` (raw returns, data path labels),
    never the scaled close label; the preset needs a model with per-target towers (model preset "branched").

Config (trainer config top key ``objectives``, absent = today's training, byte-equal config):
``{"preset": "branched", "options": {...}}`` or ``{"list": [{"name", "branch": [groups], "terms": [{"kind",
"target"?, "weight"?, **options}]}]}``. Every objective owns its branch alone; the trainer sums the objectives and
does ONE backward: because no parameter is shared and every cross-branch read is detached, each objective's gradient
stays inside its branch (docs/plans/2026-12-06-modular-trainer.md section 3.0).

Decision terms (section 3.3 / 3.4 of the plan): the decision head gives logits (long, short, flat); p = softmax.
- ``payoff``: -(p_long (r - 2c) + p_short (-r - 2c) - p_flat flat_cost), r = path_close[:, bar - 1] clipped to
  +-``clip``: linear in the move, so a wrong call costs its size, not its square (no shrinking toward "say nothing").
- ``path_direction``: p_long w(k_long) + p_short w(k_short) + p_flat flat_cost, k_side = the first bar 1..K whose
  close is on the side's right side of the entry by more than ``threshold`` (default the round trip 2c), w = the
  owner's schedule (index k - 1; the last entry = never within K); ``reward`` rho > 0 sets w(1) = -rho |r_1|.
"""

import math
from dataclasses import dataclass, field

import torch

from nig_timenet_torch.core.costs import DEFAULT_COST_PER_SIDE
from nig_timenet_torch.core.registry import Contract, Registry
from nig_timenet_torch.trainer.cross_section_loss import group_correlation, group_ranks
from nig_timenet_torch.trainer.tasks import (
    TASK_REGISTRY,
    classification_task_loss,
    compute_confidence_calibration_loss,
    evidential_task_loss,
)

__all__ = ["OBJECTIVE_TERMS", "Objective", "Term", "resolve_objectives", "objective_loss", "PATH_KEY",
           "DEFAULT_PATH_WEIGHTS", "TRUNK_GROUPS", "decision_probs"]

OBJECTIVE_TERMS = Registry("objective_term", Contract("objective_term", required_meta=("needs_target", "options")))

#: label key of the path labels (data TargetSettings.path_bars): (n, K) raw returns c_k / entry - 1
PATH_KEY = "path_close"
#: the owner-approved schedule for K = 5 (T-2): right at bar 1..5, then "never within K"
DEFAULT_PATH_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 0.9, 1.0)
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


def _nig(detach: tuple[str, ...]):
    def fn(outputs, y, term: Term, ctx: TermContext):
        tcfg = {**_target(ctx, term.target), "use_calibration_loss": False}
        view = _view(outputs, tcfg["output_keys"], detach)
        return evidential_task_loss(y[tcfg["true_key"]], view, tcfg, ctx.scheduled_vars,
                                    sample_weight=ctx.sample_weight)
    return fn


def _confidence(outputs, y, term: Term, ctx: TermContext):
    tcfg = _target(ctx, term.target)
    keys = tcfg["output_keys"]
    loss = compute_confidence_calibration_loss(y[tcfg["true_key"]], outputs[keys["mu"]].detach(),
                                               outputs[keys["confidence"]], sample_weight=ctx.sample_weight)
    return loss, {}


def _classification(outputs, y, term: Term, ctx: TermContext):
    tcfg = _target(ctx, term.target)
    return classification_task_loss(y[tcfg["true_key"]], outputs, tcfg, ctx.scheduled_vars,
                                    sample_weight=ctx.sample_weight)


def _rank_ic(outputs, y, term: Term, ctx: TermContext):
    if ctx.groups is None:
        raise ValueError("objective term 'rank_ic' needs whole-timestamp batches (SplitSettings.cross_section)")
    tcfg = _target(ctx, term.target)
    mu = outputs[tcfg["output_keys"]["mu"]].reshape(-1).to(torch.float32)
    lab = y[tcfg["true_key"]].reshape(-1).to(torch.float32)
    ic = group_correlation(mu, group_ranks(lab, ctx.groups), ctx.groups)
    return 1.0 - ic, {"rank_ic": ic.detach()}


def _task(outputs, y, term: Term, ctx: TermContext):
    """Any TASK_REGISTRY loss of a config target as it is (the trunk's difficulty objective, an auxiliary head)."""
    tcfg = _target(ctx, term.target)
    fn = TASK_REGISTRY[tcfg["task_type"]]["fn"]
    return fn(y[tcfg["true_key"]], outputs, tcfg, ctx.scheduled_vars, sample_weight=ctx.sample_weight)


def decision_probs(outputs: dict, term: Term) -> torch.Tensor:
    """(n, 3) softmax of the decision logits (long, short, flat)."""
    key = term.options.get("logits_key", "y_close_decision_logits")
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
    return float(term.options.get("cost_per_side", DEFAULT_COST_PER_SIDE))


def _payoff(outputs, y, term: Term, ctx: TermContext):
    p = decision_probs(outputs, term)
    path = _path(y, term)
    bar = int(term.options.get("bar", 1))
    r = path[:, bar - 1]
    clip = term.options.get("clip")
    if clip is not None:
        r = r.clamp(-float(clip), float(clip))
    rt = 2.0 * _cost(term)
    flat = float(term.options.get("flat_cost", rt / 4))
    pay = p[:, 0] * (r - rt) + p[:, 1] * (-r - rt) - p[:, 2] * flat
    return -pay.mean(), {"share_flat": p[:, 2].mean().detach(), "mean_pay": pay.mean().detach()}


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
    p = decision_probs(outputs, term)
    path = _path(y, term)
    weights = term.options.get("weights", DEFAULT_PATH_WEIGHTS)
    threshold = float(term.options.get("threshold", 2.0 * _cost(term)))
    pen_long, pen_short = path_penalties(path, weights, threshold, float(term.options.get("reward", 0.0)))
    flat = float(term.options.get("flat_cost", 0.25))
    per = p[:, 0] * pen_long + p[:, 1] * pen_short + p[:, 2] * flat
    return per.mean(), {"share_flat": p[:, 2].mean().detach(), "share_long": p[:, 0].mean().detach()}


OBJECTIVE_TERMS.register("nig_mean", _nig(("nu", "alpha", "beta", "confidence")), version=1, needs_target=True,
                         options=(), doc="the NIG loss as a loss of the mean: the evidence is read detached")
OBJECTIVE_TERMS.register("nig_uncertainty", _nig(("mu", "confidence")), version=1, needs_target=True, options=(),
                         doc="the NIG loss as a loss of the evidence (nu, alpha, beta): the mean is read detached")
OBJECTIVE_TERMS.register("confidence", _confidence, version=1, needs_target=True, options=(),
                         doc="the confidence calibration loss (the mean read detached; the head detaches the evidence)")
OBJECTIVE_TERMS.register("classification", _classification, version=1, needs_target=True, options=(),
                         doc="the binary classification loss of a class target")
OBJECTIVE_TERMS.register("rank_ic", _rank_ic, version=1, needs_target=True, options=(),
                         doc="1 - the rank IC inside each timestamp of a NIG target's mean (needs the group channel)")
OBJECTIVE_TERMS.register("task", _task, version=1, needs_target=True, options=(),
                         doc="the target's own TASK_REGISTRY loss (trunk difficulty, auxiliary heads)")
OBJECTIVE_TERMS.register("payoff", _payoff, version=1, needs_target=False,
                         options=("logits_key", "bar", "clip", "cost_per_side", "flat_cost"),
                         doc="the decision's expected payoff net of the round trip (linear in the move)")
OBJECTIVE_TERMS.register("path_direction", _path_direction, version=1, needs_target=False,
                         options=("logits_key", "weights", "threshold", "cost_per_side", "flat_cost", "reward"),
                         doc="the owner's path-aware direction loss: the later the price comes back, the larger")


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
    return Term(kind, target, weight, d)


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


def _branched_preset(model, targets_cfg: dict, options: dict) -> list[Objective]:
    """Every NIG target t: mean.t (nig_mean [+ rank_ic]), uncertainty.t, confidence.t; every class target:
    classification.t; the trunk (its own objective, the model's difficulty head); the decision head."""
    groups = model.param_groups()
    have = lambda *names: tuple(n for n in names if n in groups)   # noqa: E731
    rank_w = float(options.get("rank_ic_weight", 0.0))
    objs: list[Objective] = []
    for name, c in targets_cfg.items():
        task, t = c["task_type"], name.rsplit("_", 1)[0]
        if task == "evidential":
            mean_terms = [Term("nig_mean", name, float(options.get("nig_mean_weight", 1.0)))]
            if rank_w > 0:
                mean_terms.append(Term("rank_ic", name, rank_w))
            objs += [Objective(f"mean.{t}", have(f"towers.mean.{t}", f"heads.mean.{t}"), tuple(mean_terms)),
                     Objective(f"uncertainty.{t}", have(f"towers.uncertainty.{t}", f"heads.evidence.{t}"),
                               (Term("nig_uncertainty", name),))]
            if "confidence" in c["output_keys"]:
                objs.append(Objective(f"confidence.{t}", have(f"towers.confidence.{t}", f"heads.confidence.{t}"),
                                      (Term("confidence", name),)))
        elif task == "classification":
            branch = have(f"towers.classification.{t}", f"heads.classification.{t}")
            objs.append(Objective(f"classification.{t}", branch, (Term("classification", name),)))
        elif task == "difficulty":
            objs.append(Objective("trunk", have(*TRUNK_GROUPS), (Term("task", name),)))
    if "towers.decision" in groups or "heads.decision" in groups:
        dec = options.get("decision", {"payoff": 1.0})
        terms = []
        for kind, w in dec.items():
            opts = {k: v for k, v in options.get(f"{kind}_options", {}).items()}
            terms.append(Term(kind, None, float(w), opts))
        objs.append(Objective("decision", have("towers.decision", "heads.decision"), tuple(terms)))
    return objs


PRESETS = {"branched": _branched_preset}
PRESET_OPTIONS = ("rank_ic_weight", "nig_mean_weight", "decision", "payoff_options", "path_direction_options")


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
        options = dict(cfg.get("options", {}))
        bad = [k for k in options if k not in PRESET_OPTIONS]
        if bad:
            raise ValueError(f"objectives preset options: unknown {bad}; known {list(PRESET_OPTIONS)}")
        objectives = PRESETS[cfg["preset"]](model, targets_cfg, options)
        for o in objectives:      # validates the term options of a preset as well
            for t in o.terms:
                _term({"kind": t.kind, **({"target": t.target} if t.target else {}), "weight": t.weight, **t.options})
    else:
        objectives = [Objective(str(d["name"]), tuple(d["branch"]), tuple(_term(t) for t in d["terms"]))
                      for d in cfg["list"]]
    names = [o.name for o in objectives]
    if len(set(names)) != len(names):
        raise ValueError(f"objective names must be distinct, got {names}")
    _check_disjoint(objectives, groups)
    return objectives
