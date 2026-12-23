"""Round MASTER-DEV, arm OWN-MSE: MASTER's objective for our own model (``lab/direct/wide158.py --loss day_mse``).

``day_mse``: the squared error of the score against the day's z-scored raw 5-day return, without the lowest and highest
2.5 % of the day's returns (the official ``drop_extreme`` + ``zscore``), averaged inside each day and then over the days
of the batch. It takes the place of BOTH terms of the close mean (the NIG likelihood and the rank IC, on a label divided
by the predicted risk). Everything else of the training stays: rows, inputs, batches, epochs, the epoch choice."""
import dataclasses

import torch

DROP = 0.025


def day_mse(pred: torch.Tensor, ret: torch.Tensor, day: torch.Tensor, drop: float = DROP) -> torch.Tensor:
    """``pred``, ``ret``, ``day``: one row a coin and day. A day of fewer than three kept rows is left out."""
    parts = []
    for d in torch.unique(day):
        p, r = pred[day == d], ret[day == d]
        k = int(drop * len(r))
        keep = torch.argsort(r)[k:len(r) - k]
        if len(keep) >= 3:
            v = r[keep]
            parts.append(((p[keep] - (v - v.mean()) / v.std()) ** 2).mean())
    return torch.stack(parts).mean()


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
