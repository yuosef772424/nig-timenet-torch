"""Is the rebuilt artifact the old one? The weights saved in November, on the rebuilt inputs, must give the forecasts
saved with them. Runs on the code of that day (tree 00524fb).
``python check_old.py ART_R RUN_DIR SEED FOLD [FOLD ...]``: RUN_DIR holds out_s<seed>/fold_<k>_seed_<seed>."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.jobs import rolling as job
from nig_timenet_torch.workflow import flat_run, rolling_run, run, run_common
from nig_timenet_torch.workflow.rolling import rolling_folds

art_dir, old, seed = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
cfg = json.loads((old / f"out_s{seed}" / "manifest.json").read_text())["config"]
cfg = {**cfg, "artifact": art_dir, "run_dir": "/content/n9_check"}
cfg["rolling"] = {**cfg["rolling"], "seeds": [seed], "fold_ids": [int(k) for k in sys.argv[4:]]}
cfg = from_dict(job.RollingConfig, cfg)
settings, rolling = job.run_settings(cfg, "0" * 40), job.rolling_settings(cfg)
art = run_common.load_data(settings)
run_common.check_decode(art.dataset, run_common.price_targets(art.dataset))
for fold in rolling_folds(art.dataset, rolling):
    r = rolling_run._fold_run(settings, rolling, art, fold, seed, "/content/n9_check_out", None)
    run.build(r)
    where = old / f"out_s{seed}" / f"fold_{fold.index:03d}_seed_{seed}"
    best = torch.load(where / "best.pt", map_location="cpu", weights_only=False)
    fitted = {k: v.detach().cpu() for k, v in r.trainer.model.state_dict().items() if k.startswith("input_scaler")}
    gap = max(float((fitted[k] / best[k] - 1).abs().max()) for k in fitted if "std" in k)
    r.trainer.model.load_state_dict(best)
    r.trainer.model.eval()
    x, _ = flat_run.flat_inputs(art.dataset, r.idx["test"], False, False, ())
    t = flat_run.predict_stage(r.trainer, art.dataset, r.idx["test"], x, r.ident, r.device, stage="test",
                               train_end=fold.train_end, chunk=8192)
    want = pd.read_parquet(where / "test_table.parquet", columns=["timestamp", "asset", "y_close"])
    both = want.merge(t[["timestamp", "asset", "y_close"]], on=["timestamp", "asset"], how="outer",
                      suffixes=("", "_new"))
    d = (both.y_close - both.y_close_new).abs()
    row = json.loads((where / "fold_row.json").read_text())
    print(f"fold {fold.index}: rows then {len(want)} now {len(t)}, in one only {int(d.isna().sum())}; train rows then "
          f"{row['n_train']} now {len(r.idx['train'])}; scaler gap {gap:.1e}; forecast: largest gap "
          f"{d.max() / want.y_close.std():.1e} sd, correlation {both.y_close.corr(both.y_close_new):.6f}, share within "
          f"1e-4 sd {np.mean(d.dropna() < 1e-4 * want.y_close.std()):.4f}", flush=True)
