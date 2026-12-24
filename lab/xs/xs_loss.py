"""Round MASTER-DEV, arm OWN-MSE: MASTER's objective for our own model (``lab/direct/wide158.py --loss day_mse``).

``day_mse``: the squared error of the score against the day's z-scored raw 5-day return, without the lowest and highest
2.5 % of the day's returns (the official ``drop_extreme`` + ``zscore``), averaged inside each day and then over the days
of the batch. It takes the place of BOTH terms of the close mean (the NIG likelihood and the rank IC, on a label divided
by the predicted risk). Everything else of the training stays: rows, inputs, batches, epochs, the epoch choice."""
import dataclasses

import torch

DROP = 0.025


def day_mse(pred: torch.Tensor, ret: torch.Tensor, day: torch.Tensor, drop: float = DROP) -> torch.Tensor:
    """``pred``, ``ret``, ``day``: one row a coin and day. A day of fewer than three kept rows is left out. All days at
    once: a loop over them waits for the card at every day."""
    order = torch.argsort(ret, stable=True)
    order = order[torch.argsort(day[order], stable=True)]          # by day, inside a day by return
    _, g, n = torch.unique_consecutive(day[order], return_inverse=True, return_counts=True)
    p, r = pred[order], ret[order]
    place = torch.arange(len(r), device=r.device) - (n.cumsum(0) - n)[g]
    k = (drop * n.double()).long()
    kept = n - 2 * k
    w = ((place >= k[g]) & (place < (n - k)[g]) & (kept >= 3)[g]).to(r.dtype)
    m = kept.clamp(min=3).to(r.dtype)

    def total(v: torch.Tensor) -> torch.Tensor:
        return torch.zeros(len(n), dtype=v.dtype, device=v.device).index_add(0, g, v * w)

    dev = r - (total(r) / m)[g]
    std = (total(dev ** 2) / (m - 1)).sqrt()
    z = dev / torch.where(kept >= 3, std, torch.ones_like(std))[g]
    return (total((p - z) ** 2) / m).sum() / (kept >= 3).sum()


def use_day_mse(trainer, name: str = "mean.close") -> None:
    """Give the objective ``name`` of a branched trainer the loss above. Call it after the scalers are fitted: the head
    speaks in per cent (its fitted label scale), the loss in day standard deviations."""
    from nig_timenet_torch.model.scalers import FittedScale
    from nig_timenet_torch.trainer.objectives import OBJECTIVE_TERMS, PATH_KEY, Term
    scale = {float(m.value) for m in trainer.model.modules() if isinstance(m, FittedScale)}
    if len(scale) > 1 or any(v != v for v in scale):
        raise ValueError(f"one fitted label scale expected, got {scale}")
    unit = scale.pop() if scale else 1.0

    def term(outputs, y, t, ctx):
        mu = outputs[ctx.targets_cfg[t.target]["output_keys"]["mu"]].reshape(-1).float() / unit
        return day_mse(mu, y[PATH_KEY][:, -1].float(), ctx.groups), {}

    if "day_mse" in OBJECTIVE_TERMS:                               # the unit belongs to this trainer
        OBJECTIVE_TERMS.unregister("day_mse")
    OBJECTIVE_TERMS.register("day_mse", term, version=1, needs_target=True, options=())
    old = trainer.objectives
    if name not in [o.name for o in old]:
        raise ValueError(f"no objective {name!r} in {[o.name for o in old]}")
    trainer.objectives = [dataclasses.replace(o, terms=(Term("day_mse", o.terms[0].target),)) if o.name == name else o
                          for o in old]
