"""2026-12-11 (owner: vmap on the TPU): one fold of a rolling job trained for one epoch three ways, on one device:
  - solo: the normal ``steps.train`` of seed 0 (Trainer.fit);
  - stacked K: ``steps.train_stacked`` of seeds 0..K-1 (trainer.ensemble, one vmapped step for all), for each K.
Prints the wall seconds of each (training + validation of every member; the build is timed apart) and the members'
validation metric, so the cost per model and the agreement of seed 0 with its solo run can be read. Fresh run folders
under --tmp (nothing resumes). Counted for nothing (a speed check).
Usage: stack_bench.py JOB.json DEVICE [--fold 0] [--ks 8] [--epochs 1] [--max-rows N] [--tmp /tmp/stack_bench]"""
import argparse
import json
import shutil
import time
from pathlib import Path

from nig_timenet_torch.core.config import from_dict, updated
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.rolling import rolling_folds


def runs_for(settings, rolling, art, fold, seeds, tmp: Path, tag: str):
    t = time.monotonic()
    runs = []
    for seed in seeds:
        run = rolling_run._fold_run(settings, rolling, art, fold, seed, tmp / tag, tmp / tag / "ckpt")
        steps.build(run)
        run.ident = rolling_run._fold_identity(run.ident, fold, rolling)
        runs.append(run)
    return runs, time.monotonic() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("job")
    ap.add_argument("device")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--ks", default="8")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--tmp", default="/tmp/stack_bench")
    ap.add_argument("--no-solo", action="store_true")
    a = ap.parse_args()
    config = json.load(open(a.job))["config"]
    config["device"], config["train"]["compile"] = a.device, None
    config["train"]["epochs"] = a.epochs
    if a.max_rows is not None:
        config["max_rows"] = a.max_rows
    cfg = from_dict(rolling_job.RollingConfig, config)
    settings, rolling = rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)
    settings = updated(settings, {"evaluation.battery.enabled": False})
    art = run_common.load_data(settings)
    fold = rolling_folds(art.dataset, rolling)[a.fold]
    tmp = Path(a.tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    metric = "val_selection_metric"
    if not a.no_solo:
        (run,), build_s = runs_for(settings, rolling, art, fold, [0], tmp, "solo")
        t = time.monotonic()
        steps.train(run)
        s = time.monotonic() - t
        print("STACK " + json.dumps({"mode": "solo", "k": 1, "build_s": round(build_s, 1), "train_s": round(s, 1),
                                     "per_model_s": round(s, 1), "n_train": len(run.idx["train"]),
                                     metric: [h[metric] for h in run.result.history]}), flush=True)
        del run
    for k in (int(v) for v in a.ks.split(",")):
        runs, build_s = runs_for(settings, rolling, art, fold, list(range(k)), tmp, f"k{k}")
        t = time.monotonic()
        steps.train_stacked(runs)
        s = time.monotonic() - t
        print("STACK " + json.dumps({"mode": "stacked", "k": k, "build_s": round(build_s, 1), "train_s": round(s, 1),
                                     "per_model_s": round(s / k, 1),
                                     metric: [[h[metric] for h in r.result.history] for r in runs]}), flush=True)
        del runs


if __name__ == "__main__":
    main()
