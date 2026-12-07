"""Round 13 (PREREGISTERED.md "Round 13", owner 2026-12-07): W2's trained fold models on coins they never saw.
For every fold x seed: rebuild W2's fold run on the 23-coin artifact (the scalers are fitted on the fold's train rows,
as in training), load the fold's best weights (what W2's own test used), then
- "check": re-predict W2's own test rows and compare with its saved test table (the restore is exact, or stop);
- "old":   the 23 coins on the wide artifact (round 10's build, the same candles), on the fold's test timestamps; the
           control for the wide build (its cross-asset channels see 120 coins);
- "new":   the coins of the wide artifact that are not among the 23, on the same timestamps, as their own cross-section.
Each group's fold folder gets `test_table.parquet` + `panel_frame_test.parquet`, so `read_r6.py` / `seeds4.py` read it.
No weight changes, no training. Usage:
  unseen_coins.py JOB_JSON ART23 ART_WIDE OUT SEED:CKPT_ROOT [SEED:CKPT_ROOT ...]
  (CKPT_ROOT = the job's run_dir, e.g. .../modular-rolling-w2-001/train for seeds 0 / 1, ...-w2b-001/train for 2 / 3)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.config import from_dict, updated
from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.jobs import rolling as rolling_job
from nig_timenet_torch.trainer import checkpoint
from nig_timenet_torch.trainer.trainer import FitResult
from nig_timenet_torch.workflow import rolling_run, run_common
from nig_timenet_torch.workflow import run as steps
from nig_timenet_torch.workflow.panel_report import frame_path, stage_frame
from nig_timenet_torch.workflow.prediction_table import write_table
from nig_timenet_torch.workflow.rolling import rolling_folds


def settings_of(config: dict, artifact: str, wide: bool):
    c = json.loads(json.dumps(config))
    c["artifact"] = artifact
    if wide:     # every coin and every row of the given parts (the parts are chosen here, by coin and time)
        c["max_rows"] = None
        c["split"] = {**c.get("split", {}), "top_coins": None}
    cfg = from_dict(rolling_job.RollingConfig, c)
    return rolling_job.run_settings(cfg), rolling_job.rolling_settings(cfg)


def times_and_coins(dataset: dict):
    ts = np.asarray(dataset["last_candles"])[:, TS_COL].astype(np.int64)
    names = np.empty(len(ts), dtype=object)
    for b in dataset["asset_bounds"]:
        names[b["start"]:b["end"]] = b["name"]
    return ts, names


def write_group(run, out: Path) -> int:
    steps.test_step(run)
    write_table(out / "test_table.parquet", run.extra["tables"]["test"], run.ident)
    stage_frame(run, "test").to_parquet(frame_path(out, "test"), index=False)
    n = len(run.idx["test"])
    run.x.clear(), run.y.clear(), run.extra.pop("tables", None)
    return n


def main(job: str, art23: str, art_wide: str, out: str, pairs: list[str]) -> None:
    config = json.loads(Path(job).read_text(encoding="utf-8"))["config"]
    s23, rolling = settings_of(config, art23, wide=False)
    sw, _ = settings_of(config, art_wide, wide=True)
    a23, aw = run_common.load_data(s23), run_common.load_data(sw)
    old = {b["name"] for b in a23.dataset["asset_bounds"]}
    tw, cw = times_and_coins(aw.dataset)
    is_old = np.isin(cw, list(old))
    print(f"wide artifact: {len(set(cw))} coins, {int((~is_old).sum())} rows of {len(set(cw) - old)} unseen coins",
          flush=True)
    out = Path(out)
    for pair in pairs:
        seed, root = pair.split(":", 1)
        seed = int(seed)
        for fold in rolling_folds(a23.dataset, rolling):
            tmp = out / "check" / rolling_run.fold_dir("", fold.index, seed)
            run = rolling_run._fold_run(s23, rolling, a23, fold, seed, tmp, None)
            steps.build(run)                    # the fold's scalers, fitted on its train rows as in training
            ckpt = rolling_run.fold_dir(root, fold.index, seed) / "ckpt"
            run.trainer.model.load_state_dict(checkpoint.load_best(ckpt))
            run.ident = rolling_run._fold_identity(run.ident, fold, rolling)
            run.extra["trained_on_fold"] = fold.index
            ck = checkpoint.load_checkpoint(ckpt)        # the fit record, as run_restore.restore reads it (the
            tr = ck["tracker"]                           # identity check is skipped: the code moved since W2 ran)
            run.result = FitResult(list(ck["history"]), int(ck["epochs_done"]), tr["best_epoch"], tr["best"], False,
                                   True, True)
            # check: W2's own test rows give W2's own saved decision logits
            t23 = np.unique(np.asarray(a23.dataset["last_candles"])[run.idx["test"], TS_COL].astype(np.int64))
            steps.test_step(run)
            mine = run.extra["tables"]["test"]
            saved = pd.read_parquet(Path(root).parent / "out" / rolling_run.fold_dir("", fold.index, seed)
                                    / "test_table.parquet")
            cols = [c for c in saved.columns if c in mine.columns and pd.api.types.is_float_dtype(saved[c])]
            diff = float(np.nanmax(np.abs(mine[cols].to_numpy(float) - saved[cols].to_numpy(float))))
            print(f"fold {fold.index} seed {seed}: check max |diff| of every float column {diff:.2e} "
                  f"on {len(saved)} rows", flush=True)
            if not diff < 1e-3:
                raise SystemExit(f"the restored model does not reproduce W2's test table (diff {diff})")
            run.x.clear(), run.y.clear(), run.extra.pop("tables", None)
            for group, keep in (("old", is_old), ("new", ~is_old)):
                idx = np.flatnonzero(keep & np.isin(tw, t23))
                if not len(idx):
                    print(f"  {group}: no rows", flush=True)
                    continue
                wrun = steps.prepare_split(updated(sw, {"train.seed": seed}), aw, (idx[:2000], idx[:2000], idx),
                                           run.bounds, out / group / rolling_run.fold_dir("", fold.index, seed))
                rolling_run._reuse(wrun, run, fold, rolling)
                n = write_group(wrun, wrun.out)
                print(f"  {group}: {n} test rows, {len(set(cw[idx]))} coins", flush=True)
            del run
            torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main(*sys.argv[1:5], sys.argv[5:])
