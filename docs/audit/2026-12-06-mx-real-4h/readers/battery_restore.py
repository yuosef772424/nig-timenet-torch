"""The battery on a rolling study that ran without it (`battery: false`, the fast path), owner 2026-12-07 (Y365).
For every finished fold x seed of the study (its `out/fold_*/fold_row.json`): rebuild the fold run (the scalers fitted
on the fold's train rows, as in training), load the fold's best weights, re-predict its test rows and compare with the
saved test table (the restore is exact to 1e-3, or stop), then run the battery (`workflow.run.battery_step`) into
DEST/fold_*_seed_* (`battery_report.txt`, `battery_profit.json`, the battery tables). No training, no weight changes;
a fold-seed whose DEST folder already has `battery_profit.json` is skipped, so the script can run again as folds end.
Usage: battery_restore.py JOB_JSON ARTIFACT STUDY_ROOT DEST
  (STUDY_ROOT holds `train` (the checkpoints) and `out` (the fold folders), e.g. .../modular-rolling-y365-001)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.trainer import checkpoint
from nig_timenet_torch.trainer.trainer import FitResult
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.battery_run import PROFIT_JSON
from nig_timenet_torch.workflow.rolling import rolling_folds


#: the restore check: exact to 1e-3 on the training device; a GPU-trained study restored on a CPU differs by GPU / CPU
#: float arithmetic (up to 1.1e-3 seen on y365s8, 2026-12-11), so 1e-2 there (PREREGISTERED.md Round BAT amendment)
TOL, CPU_TOL = 1e-3, 1e-2


def settings_of(config: dict, artifact: str):
    c = json.loads(json.dumps(config))
    c["artifact"], c["battery"] = artifact, True
    if c.get("device") == "cuda" and not torch.cuda.is_available():
        global TOL
        c["device"], TOL = "cpu", CPU_TOL                    # a CPU runtime restores a GPU-trained study
    c["train"] = {**c.get("train", {}), "compile": None}     # inference only: no compile time
    cfg = from_dict(rolling_job.RollingConfig, c)
    return rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)


def restored(s, rolling, art, fold, seed, root: Path, dest: Path):
    run = rolling_run._fold_run(s, rolling, art, fold, seed, dest, None)    # writes to dest/fold_*_seed_*
    steps.build(run)
    ckpt = rolling_run.fold_dir(root / "train", fold.index, seed) / "ckpt"
    run.trainer.model.load_state_dict(checkpoint.load_best(ckpt))
    run.ident = rolling_run._fold_identity(run.ident, fold, rolling)
    run.extra["trained_on_fold"] = fold.index
    ck = checkpoint.load_checkpoint(ckpt)
    tr = ck["tracker"]
    run.result = FitResult(list(ck["history"]), int(ck["epochs_done"]), tr["best_epoch"], tr["best"], False, True, True)
    return run


def main(job: str, artifact: str, study_root: str, dest: str) -> None:
    config = json.loads(Path(job).read_text(encoding="utf-8"))["config"]
    s, rolling = settings_of(config, artifact)
    art = run_common.load_data(s)
    root, dest = Path(study_root), Path(dest)
    for fold in rolling_folds(art.dataset, rolling):
        for seed in rolling.seeds:
            name = rolling_run.fold_dir("", fold.index, seed)
            saved_dir = root / "out" / name
            if not (saved_dir / "fold_row.json").is_file():
                print(f"{name}: not finished, skipped", flush=True)
                continue
            if (dest / name / PROFIT_JSON).is_file():
                print(f"{name}: battery already there, skipped", flush=True)
                continue
            run = restored(s, rolling, art, fold, seed, root, dest)
            steps.test_step(run)
            mine, saved = run.extra["tables"]["test"], pd.read_parquet(saved_dir / "test_table.parquet")
            cols = [c for c in saved.columns if c in mine.columns and pd.api.types.is_float_dtype(saved[c])]
            diff = float(np.nanmax(np.abs(mine[cols].to_numpy(float) - saved[cols].to_numpy(float))))
            print(f"{name}: check max |diff| of every float column {diff:.2e} on {len(saved)} rows", flush=True)
            if not diff < TOL:
                raise SystemExit(f"{name}: the restored model does not reproduce the saved test table (diff {diff})")
            steps.battery_step(run)
            verdict = json.loads((run.out / PROFIT_JSON).read_text(encoding="utf-8")).get("verdict", {})
            print(f"{name}: " + " | ".join(r.strip() for r in verdict.get("rows", [])[:2]), flush=True)
            del run
            torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main(*sys.argv[1:5])
