"""Round N9: the single-coin GRU of November (arm R of rolling-r23-001), its code and its settings, on another target.
Runs on the code of that day (tree 00524fb). ``python train_n9.py ARTIFACT OLD_RUN_DIR OUT SEED``: 7 folds; a finished
fold is not trained again. Writes OUT/s<seed>/<fold>_{val,test}.parquet (timestamp, asset, mu) and its log line."""
import json
import sys
import time
from pathlib import Path

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as job
from nig_timenet_torch.workflow import flat_run, rolling_run, run_common
from nig_timenet_torch.workflow.rolling import rolling_folds

art_dir, old, out, seed = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
cfg = json.loads((old / "out_s2" / "manifest.json").read_text())["config"]
local = f"/content/n9_ckpt/{Path(art_dir).name}_{seed}"
cfg = {**cfg, "artifact": art_dir, "run_dir": local, "day_metrics": False}
cfg["rolling"] = {k: v for k, v in cfg["rolling"].items() if k != "fold_ids"} | {"seeds": [seed]}
cfg = from_dict(job.RollingConfig, cfg)
settings, rolling = job.run_settings(cfg, "0" * 40), job.rolling_settings(cfg)
art = run_common.load_data(settings)
run_common.check_decode(art.dataset, run_common.price_targets(art.dataset))
(out / f"s{seed}").mkdir(parents=True, exist_ok=True)
for fold in rolling_folds(art.dataset, rolling):
    done = out / f"s{seed}" / f"{fold.index}_test.parquet"
    if done.exists():
        continue
    t0 = time.time()
    r = rolling_run._fold_run(settings, rolling, art, fold, seed, f"{local}_out", local)
    rolling_run._train_fold(r, fold, None)
    r.trainer.model.eval()
    for stage in ("val", "test"):
        x, _ = flat_run.flat_inputs(art.dataset, r.idx[stage], False, False, ())
        t = flat_run.predict_stage(r.trainer, art.dataset, r.idx[stage], x, r.ident, r.device, stage=stage,
                                   train_end=fold.train_end, chunk=8192)
        t = t[["timestamp", "asset", "y_close"]].rename(columns={"y_close": "mu"})
        tmp = done.with_name(f"{fold.index}_{stage}.tmp")
        t.to_parquet(tmp)
        tmp.rename(done.with_name(f"{fold.index}_{stage}.parquet"))
    print(f"FOLD {fold.index} seed {seed} best epoch {r.result.best_epoch} of {r.result.epochs_done}, train "
          f"{len(r.idx['train'])} val {len(r.idx['val'])} test {len(r.idx['test'])}, {time.time() - t0:.0f} s",
          flush=True)
print("SEED ENDS", flush=True)
