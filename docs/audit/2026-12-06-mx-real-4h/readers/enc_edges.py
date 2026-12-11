"""Round ENC, next hypothesis 2 (docs/results/enc-001.md): the edge-bin occupancy per fold.

The named cause of ENC's fold-4 loss: the bin edges are TRAIN quantiles, and in a shifted regime the encoder's inputs
move into the end bins. Per fold this rebuilds the fold's model exactly as the rolling job does (`prepare_split`,
`build`: the scalers and the encoder edges are fitted on that fold's TRAIN rows; no weights are needed, the encoder's
input does not depend on them), runs the untrained model over TRAIN, VAL and TEST, and counts, over every bar of every
window and every channel, the share of the encoder's inputs in the first bin, in the last bin, and outside the TRAIN
range (below the lowest edge or above the highest). By construction each bin holds about 1 / K of TRAIN.

Usage: [ARTIFACT=/content/art/y365_23_path5] python enc_edges.py JOB.json [FOLDS...]
(FOLDS default: all of the job's folds)
Prints one line per fold x stage and, per fold, the TEST end-bin share / its TRAIN share.
"""

import json
import os
import sys

import torch

from nig_timenet_torch.core.config import from_dict, updated
from nig_timenet_torch.jobs.rolling import RollingConfig, rolling_settings, run_settings
from nig_timenet_torch.model.modular.stems import BinEncoder
from nig_timenet_torch.workflow import flat_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.rolling import fold_with_val, rolling_folds


class Counter:
    """A forward pre-hook on the BinEncoder: counts its inputs by bin (end bins and outside the TRAIN range)."""

    def __init__(self, enc: BinEncoder):
        self.reset()
        enc.register_forward_pre_hook(self)

    def reset(self):
        self.n = self.first = self.last = self.below = self.above = 0

    def __call__(self, module, args):
        x = args[0].detach().float()
        e = module.edges.to(x.device)            # (C, K + 1)
        self.n += x.numel()
        self.first += int((x < e[:, 1]).sum())
        self.last += int((x > e[:, -2]).sum())
        self.below += int((x < e[:, 0]).sum())
        self.above += int((x > e[:, -1]).sum())

    def shares(self) -> dict:
        n = max(self.n, 1)
        return {"first": self.first / n, "last": self.last / n, "ends": (self.first + self.last) / n,
                "outside": (self.below + self.above) / n}


def main(argv: list[str]) -> int:
    job = json.load(open(argv[0]))["config"]
    job["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    job["train"]["compile"], job["workers"] = None, 1
    job["artifact"] = os.environ.get("ARTIFACT", job["artifact"])     # the local copy, as the round's runner does
    cfg = from_dict(RollingConfig, job)
    settings, rolling = run_settings(cfg), rolling_settings(cfg)
    art = run_common.load_data(settings)
    folds = rolling_folds(art.dataset, rolling)
    wanted = [int(f) for f in argv[1:]] or [f.index for f in folds]
    s0 = settings.split
    print(f"== {argv[0]}: encode {cfg.model_overrides['overrides'].get('stem.encode')}, folds {wanted}")
    for fold in (f for f in folds if f.index in wanted):
        plan, cut_v = fold_with_val(fold, rolling.embargo, rolling.val_share)
        s = updated(settings, {"train.seed": rolling.seeds[0], "run_dir": f"/tmp/enc_edges/{fold.index}"})
        run = steps.prepare_split(s, art, (plan.train_idx, plan.val_idx, plan.test_idx), (cut_v, fold.train_end))
        steps.build(run)
        enc = next(m for m in run.trainer.model.modules() if isinstance(m, BinEncoder))
        count, k = Counter(enc), enc.edges.shape[1] - 1
        res = {}
        run.trainer.model.eval()
        for stage in ("train", "val", "test"):
            if stage not in run.x:
                run.x[stage], run.y[stage] = flat_run.flat_inputs(run.dataset, run.idx[stage], s0.cross_section,
                                                                  s0.coin_channel, settings.data.input_timeframes)
            count.reset()
            with torch.no_grad():
                flat_run.predict_stage(run.trainer, run.dataset, run.idx[stage], run.x[stage], run.ident,
                                       run.device, stage=stage, train_end=run.bounds[0],
                                       chunk=settings.evaluation.chunk, fold=fold.index)
            res[stage] = count.shares()
            r = res[stage]
            print(f"fold {fold.index} {stage:5s} rows {len(run.idx[stage]):6d}  first bin {r['first']:.3f}  "
                  f"last bin {r['last']:.3f}  ends {r['ends']:.3f} (1 bin = {1 / k:.3f})  "
                  f"outside TRAIN range {r['outside']:.4f}", flush=True)
        t, tr = res["test"], res["train"]
        print(f"fold {fold.index} TEST / TRAIN: ends {t['ends'] / max(tr['ends'], 1e-9):.2f} x, "
              f"outside {t['outside']:.4f} vs {tr['outside']:.4f}", flush=True)
        del run
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
