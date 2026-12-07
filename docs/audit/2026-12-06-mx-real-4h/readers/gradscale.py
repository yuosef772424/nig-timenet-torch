"""How large is each joined term's gradient on the trunk, against the difficulty's? (fixture data, tiny model, CPU)"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, ".")   # run from the repo root
from nig_timenet_torch.core.config import updated  # noqa: E402
from nig_timenet_torch.data_io.loading import LoaderSettings  # noqa: E402
from nig_timenet_torch.trainer.objectives import Objective, objective_loss  # noqa: E402
from nig_timenet_torch.workflow import run as steps  # noqa: E402
from nig_timenet_torch.workflow.settings import RunSettings  # noqa: E402
from tests.workflow.test_branched_run import art_path  # noqa: E402,F401

tmp = Path(tempfile.mkdtemp())
art = art_path.__wrapped__(tmp)
over = {"train.epochs": 1, "train.batch_size": 64, "train.device": "cpu", "evaluation.battery.enabled": False,
        "model.architecture": "modular",
        "model.overrides": {"preset": ["branched", "tail4"], "overrides": {"towers.mean.trunk_grad": 1.0,
                                                                          "towers.decision.trunk_grad": 1.0}},
        "train.objectives": "branched", "train.decision_loss": "payoff", "train.grad_clip_norm": 1.0,
        "train.decision_options": {"payoff": {"bar": 5, "flat_cost": 0.0, "relative": True, "risk_scaled": True}},
        "train.trunk_joins": ("mean.high", "mean.low", "mean.close", "decision"), "split.cross_section": True,
        "train.cross_section_loss": "rank_ic", "train.selection_metric": "val_rank_ic_min_reg"}
s = updated(RunSettings(run_dir=str(tmp / "run"), data=LoaderSettings(name=str(art))), over)
run = steps.build(steps.prepare(s, tmp / "out"))
import nig_timenet_torch.trainer.trainer as trm  # noqa: E402

cap = {}
orig = trm.branch_audit


def spy(model, objectives, x, y, ctx, **kw):
    cap.update(x=x, y=y, ctx=ctx)
    return orig(model, objectives, x, y, ctx, **kw)


trm.branch_audit = spy
steps.train(run)
tr = run.trainer
trunk = [o for o in tr.objectives if o.name == "trunk"][0]
params = [p for p in tr.model.param_groups()["trunk"] if p.requires_grad]
model = tr.model
model.train()
for epoch_state in ("after 1 epoch",):
    out = model(cap["x"])
    for t in trunk.terms:
        loss, _ = objective_loss(Objective("t", (), (t,)), out, cap["y"], cap["ctx"])
        g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        n = torch.sqrt(sum((v ** 2).sum() for v in g if v is not None))
        print(f"{epoch_state}: term {t.kind:14s} {t.target or '':10s} loss {loss.item():+.4f} "
              f"trunk grad norm {n.item():.2e}")
