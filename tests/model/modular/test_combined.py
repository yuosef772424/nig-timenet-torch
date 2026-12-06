"""The modular model with routed experts AND the trunk's difficulty objective together (MX2 + MX6, merged by the
lead): both stages build, the routing table still keeps the uncertainty / confidence losses out of the shared layers,
and the run's own trainer trains it two epochs with finite losses."""

import math

import torch

from nig_timenet_torch.core.schema import TARGET_COLUMNS
from nig_timenet_torch.trainer.tracker import EarlyStopSettings
from nig_timenet_torch.trainer.trainer import FitSettings
from nig_timenet_torch.workflow import flat_run
from nig_timenet_torch.workflow.settings import RunSettings
from tests.model.modular.helpers import data, fitted

SHARED = ("stem.", "trunk.", "experts.", "router.")


def test_experts_and_difficulty_build_route_and_train():
    model, x, y = fitted("tiny", "moe4", "difficulty")
    stages = [r["stage"] for r in model.describe()]
    assert {"regime", "router", "experts", "trunk_objective"} <= set(stages)
    out = model(x)
    unc = sum(out[k].sum() for k in out if k.endswith(("_nu", "_alpha", "_beta", "_confidence")))
    named = [(n, p) for n, p in model.named_parameters() if n.startswith(SHARED)]
    grads = torch.autograd.grad(unc, [p for _, p in named], allow_unused=True)
    assert all(g is None or float(g.abs().max()) == 0.0 for g in grads)      # own-loss towers stay out
    tr = flat_run._trainer(RunSettings(run_dir="unused"), model, tuple(TARGET_COLUMNS))
    x2, y2 = data(n=32, seed=5)
    result = tr.fit(x, y, x2, y2, FitSettings(epochs=2, batch_size=16,
                                              early_stop=EarlyStopSettings(restore_best_weights=False)))
    assert result.epochs_done == 2
    assert all(math.isfinite(v) for h in result.history for k, v in h.items() if k.startswith(("train_", "val_"))
               and isinstance(v, float))
    assert model.router_stats()["load"]
