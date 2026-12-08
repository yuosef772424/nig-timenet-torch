"""VAL check of the M2 decision head's selective book (VAL = Jul 2022 .. Jan 2023, a falling market; TEST was rising).
Restores the trained fold model (best weights) and predicts VAL; the same books as sel_r5 plus placebos.
Usage: val_r5.py CONFIG.json TRAIN_ROOT OUT_ROOT"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from read_r5 import side_book  # noqa: E402

from nig_timenet_torch.core.config import from_dict  # noqa: E402
from nig_timenet_torch.jobs.rolling import RollingConfig, rolling_settings, run_settings  # noqa: E402
from nig_timenet_torch.workflow import flat_run, run_common  # noqa: E402
from nig_timenet_torch.workflow import rolling_run as rr  # noqa: E402
from nig_timenet_torch.workflow import run as steps  # noqa: E402
from nig_timenet_torch.workflow.rolling import rolling_folds  # noqa: E402
from nig_timenet_torch.workflow.run_restore import restore  # noqa: E402

cfg_path, train_root, out_root = sys.argv[1:4]
cfg = from_dict(RollingConfig, json.load(open(cfg_path)))
s = run_settings(cfg)
ro = rolling_settings(cfg)
art = run_common.load_data(s)
fold = rolling_folds(art.dataset, ro)[0]
rng = np.random.default_rng(2)
for seed in ro.seeds:
    run = rr._fold_run(s, ro, art, fold, seed, "/content/tmp_val", train_root)
    steps.build(run)
    run.ident = rr._fold_identity(run.ident, fold, ro)
    restore(run)
    out = {}
    for st in ("val", "test"):
        x, y = flat_run.flat_inputs(run.dataset, run.idx[st], s.split.cross_section, s.split.coin_channel,
                                    s.data.input_timeframes)
        t = flat_run.predict_stage(run.trainer, run.dataset, run.idx[st], x, run.ident, run.device, stage=st,
                                   train_end=run.bounds[0], chunk=s.evaluation.chunk, fold=0)
        r5 = y["path_close"].numpy()[:, 4].astype(np.float64)
        ts = pd.to_datetime(t["timestamp"]).dt.tz_localize(None)
        tsi = ts.to_numpy().astype("datetime64[ns]").astype(np.int64)
        days = ts.dt.floor("D").to_numpy()
        rel5 = r5 - pd.Series(r5).groupby(tsi).transform("mean").to_numpy()
        sdiff = np.exp(t["y_close_difficulty"].to_numpy(np.float64))
        wgt = np.clip(sdiff.mean() / sdiff, 0.2, 5.0)
        lg = t[[c for c in t.columns if "decision_logits" in c]].to_numpy(np.float64)
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        m = p[:, 0] - p[:, 1]
        mkt = pd.Series(r5).groupby(tsi).transform("mean").to_numpy()
        print(f"== seed {seed} {st.upper()}: rows {len(t)}, mean market 5-bar move {np.nanmean(mkt) * 100:+.3f}%, "
              f"check: test_table path ok {np.isfinite(r5).mean():.2f}")
        for q in (0.01, 0.05, 0.10):
            rk = pd.Series(np.abs(m)).groupby(tsi).rank(pct=True).to_numpy()
            side = np.where(rk > 1 - q, np.sign(m), 0.0)
            n, nl = int((side != 0).sum()), int((side > 0).sum())
            sig_rk = pd.Series(sdiff).groupby(tsi).rank(pct=True).to_numpy()
            plac = np.where(sig_rk > 1 - q, 1.0, 0.0)                   # top predicted risk, long
            rs = np.where(rng.random(len(t)) < n / len(t), np.where(rng.random(len(t)) < nl / max(n, 1), 1.0, -1.0), 0)
            print(f"  top {q:4.0%} per-time  long {nl / max(n, 1):.2f} rel   {side_book(side, rel5, wgt, days)}")
            print(f"                       absolute (unhedged)  {side_book(side, r5, wgt, days)}")
            print(f"      placebo top risk long rel             {side_book(plac, rel5, wgt, days)}")
            print(f"      placebo random same size / long share {side_book(rs, rel5, wgt, days)}")
