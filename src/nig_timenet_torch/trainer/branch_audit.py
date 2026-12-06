"""PURPOSE: The branch audit of branched training: on one batch, the gradient of every objective (and of every model
    extra loss) on every param group; refuses a gradient outside the owner's branch and a group no loss trains.
TAGS: branch audit, gradient isolation, branch per loss, autograd grad, param groups, owner isolation rule, refuse
PITFALLS: exact: a gradient outside the branch must be None or all zeros (a stop-gradient gives exact zeros; any
    leak, however small, is an error); dropout is on (train mode) so the audit sees the training graph; an extra loss
    (router z-loss, a Bayesian KL) belongs to the objective whose branch holds every parameter it reaches.

Why: the owner's rule (2026-12-06) is that each loss reaches a region no other loss reaches, and the trunk is not
affected by the branch losses. The model's stop-gradients and the objectives' detached reads give that by design;
this check makes it a fact of every run instead of an assumption (docs/plans/2026-12-06-modular-trainer.md 3.0).
"""

import torch

from nig_timenet_torch.trainer.objectives import Objective, TermContext, objective_loss

__all__ = ["BranchIsolationError", "branch_audit"]


class BranchIsolationError(RuntimeError):
    """A loss reaches a parameter group outside its branch, or a group is trained by no loss."""


def _norms(loss: torch.Tensor, groups: dict[str, list[torch.nn.Parameter]]) -> dict[str, float]:
    flat = [(g, p) for g, ps in groups.items() for p in ps if p.requires_grad]
    if not loss.requires_grad:
        return {g: 0.0 for g in groups}
    with torch.backends.cudnn.flags(enabled=False):     # cuDNN RNNs refuse autograd.grad on some graphs
        grads = torch.autograd.grad(loss, [p for _, p in flat], retain_graph=True, allow_unused=True)
    out = dict.fromkeys(groups, 0.0)
    for (g, _), gr in zip(flat, grads, strict=True):
        if gr is not None:
            out[g] += float(gr.detach().to(torch.float64).square().sum())
    return {g: v ** 0.5 for g, v in out.items()}


def branch_audit(model, objectives: list[Objective], x, y: dict, ctx: TermContext, *,
                 allow_untrained: tuple[str, ...] = ()) -> dict:
    """{"objectives": {name: {group: grad norm}}, "extra": {module: {group: norm}}, "owner": {group: objective}}.
    Raises BranchIsolationError on a leak or an untrained group (``allow_untrained`` names groups left as they are)."""
    groups = model.param_groups()
    owner = {g: o.name for o in objectives for g in o.branch}
    was_training = model.training
    model.train()
    try:
        with torch.backends.cudnn.flags(enabled=False):    # cuDNN RNNs refuse autograd.grad on some graphs
            outputs = model(x)
            table = {o.name: _norms(objective_loss(o, outputs, y, ctx)[0], groups) for o in objectives}
            extra_fn = getattr(model, "extra_losses", None)
            extra = {n: _norms(v, groups) for n, v in (extra_fn() if extra_fn else {}).items()}
    finally:
        model.train(was_training)
    problems = []
    for o in objectives:
        leaks = {g: n for g, n in table[o.name].items() if n > 0 and g not in o.branch}
        if leaks:
            problems.append(f"objective {o.name!r} reaches {sorted(leaks)} outside its branch {list(o.branch)} "
                            f"(grad norms {leaks})")
    extra_owner = {}
    for name, norms in extra.items():
        reached = {owner[g] if g in owner else None for g, n in norms.items() if n > 0}
        if None in reached or len(reached) > 1:
            problems.append(f"extra loss {name!r} reaches the branches of {sorted(map(str, reached))}: an extra loss "
                            "must stay inside one objective's branch")
        elif reached:
            extra_owner[name] = reached.pop()
    trained = {g for o in objectives for g, n in table[o.name].items() if n > 0 and g in o.branch}
    untrained = [g for g in groups if g not in trained and g not in allow_untrained]
    if untrained:
        problems.append(f"param groups trained by no objective on the audit batch: {untrained} (give them an "
                        "objective, or list them as allowed untrained)")
    report = {"objectives": table, "extra": extra, "extra_owner": extra_owner, "owner": owner,
              "branches": {o.name: list(o.branch) for o in objectives}}
    if problems:
        raise BranchIsolationError("branch audit failed:\n- " + "\n- ".join(problems))
    return report
