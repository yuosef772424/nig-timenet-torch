"""PURPOSE: Export one fold of a rolling study (every seed) as the bot's model folder: per seed a
    ``workflow.live_model`` folder (``live_model.json`` + ``best.pt``) and ``ensemble.json``; each seed is checked:
    the rebuilt run against the saved test table, the exported folder against the run's model.
TAGS: export ensemble, live model, rolling fold, seeds, bot model folder, restore check, best weights
PITFALLS: runs where the study's artifact and checkpoints are (Colab); the fold run is rebuilt from the job config as
    in training (scalers fitted on the fold's train rows, saved inside the weights); the check tolerance is 1e-2 when
    a GPU-trained model is re-predicted on a CPU (float arithmetic), 1e-3 on the training device; a study trained with
    a different code version restores only with NIG_RESUME_ALLOW_CODE_SHA=1 (same rule as resume).
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.trade.signals import DIFFICULTY, ENSEMBLE_JSON, LOGITS
from nig_timenet_torch.trainer import checkpoint
from nig_timenet_torch.trainer.groups import row_groups
from nig_timenet_torch.trainer.trainer import FitResult
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.live_model import export_live_model, load_live_model
from nig_timenet_torch.workflow.rolling import rolling_folds

__all__ = ["export_fold", "main"]


def _settings(config: dict, artifact: str, device: str):
    c = json.loads(json.dumps(config))
    c["artifact"], c["battery"], c["device"] = artifact, False, device
    c["train"] = {**c.get("train", {}), "compile": None}
    cfg = from_dict(rolling_job.RollingConfig, c)
    return rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)


def export_fold(job_json, artifact: str, study_root, fold_index: int, dest, device: str = "cpu") -> dict:
    """Write ``dest/seed_<k>/`` for every seed of fold ``fold_index`` and ``dest/ensemble.json``; returns the json."""
    raw = json.loads(Path(job_json).read_text(encoding="utf-8"))
    config = raw.get("config", raw)               # a job file, or the bare config the runner wrote
    s, rolling = _settings(config, artifact, device)
    art = run_common.load_data(s)
    fold = next(f for f in rolling_folds(art.dataset, rolling) if f.index == fold_index)
    root, dest = Path(study_root), Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    tol = 1e-2 if device == "cpu" else 1e-3
    seeds, checks = [], {}
    for seed in rolling.seeds:
        name = str(rolling_run.fold_dir("", fold.index, seed))
        ckpt = rolling_run.fold_dir(root / "train", fold.index, seed) / "ckpt"
        out = dest / f"seed_{seed}"
        out.mkdir(exist_ok=True)
        run = rolling_run._fold_run(s, rolling, art, fold, seed, dest / "_work" / name, None)
        steps.build(run)
        run.trainer.model.load_state_dict(checkpoint.load_best(ckpt))
        shutil.copy2(ckpt / checkpoint.BEST, out / checkpoint.BEST)
        export_live_model(run, out)
        ck = checkpoint.load_checkpoint(ckpt)
        tr = ck["tracker"]
        run.result = FitResult(list(ck["history"]), int(ck["epochs_done"]), tr["best_epoch"], tr["best"], False,
                               True, True)
        saved = root / "out" / name / "test_table.parquet"
        cols = [*LOGITS, DIFFICULTY]
        if saved.is_file():                       # the rebuilt run reproduces the saved test table
            mine, ref = run.table("test"), pd.read_parquet(saved)
            checks[name] = float(np.nanmax(np.abs(mine[cols].to_numpy() - ref[cols].to_numpy())))
            if not checks[name] < tol:
                raise SystemExit(f"{name}: the rebuilt model does not reproduce the saved test table ({checks[name]})")
        lm = load_live_model(out, device)          # the exported folder gives the same outputs as the run's model
        x = run.x["test"] if "test" in run.x else run.x["val"]
        g = row_groups(x).cpu().numpy()
        n = int(np.searchsorted(g, g[0] + 8))      # the first 8 whole timestamps
        with torch.no_grad():
            a, b = lm.model(x[:n].to(device)), run.trainer.model.eval()(x[:n].to(run.device))
        same = max(float((a[k].cpu() - b[k].cpu()).abs().max()) for k in a)
        print(f"{name}: exported; test table diff {checks.get(name, float('nan')):.2e}, exported vs run model "
              f"{same:.2e}", flush=True)
        if not same < 1e-4:
            raise SystemExit(f"{name}: the exported folder does not give the run model's outputs ({same})")
        seeds.append(out.name)
        del run
    shutil.rmtree(dest / "_work", ignore_errors=True)
    spec = {"schema": "ensemble/1", "seeds": seeds, "study": str(root), "fold": fold.index,
            "train_end": str(fold.train_end) if hasattr(fold, "train_end") else "", "checks": checks,
            "book": {"kind": "E5 split", "hold_bars": 5, "cut": 0.975, "w_clip": [0.2, 5.0]}}
    (dest / ENSEMBLE_JSON).write_text(json.dumps(spec, indent=1, default=str), encoding="utf-8")
    return spec


def main(argv=None) -> None:
    """``python -m nig_timenet_torch.trade.export JOB_JSON ARTIFACT STUDY_ROOT FOLD DEST [--device cpu]``"""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("job")
    ap.add_argument("artifact")
    ap.add_argument("study_root")
    ap.add_argument("fold", type=int)
    ap.add_argument("dest")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    export_fold(a.job, a.artifact, a.study_root, a.fold, a.dest, a.device)


if __name__ == "__main__":
    main()

