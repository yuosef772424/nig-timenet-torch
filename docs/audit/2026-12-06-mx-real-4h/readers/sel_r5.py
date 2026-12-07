"""Does the M2 decision head gain per trade when only its most confident trades are kept? (maker, 5-bar, relative,
risk-sized). Placebos of the same size: top sigma long, random with the same long share."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd
from read_r5 import load, side_book  # noqa: E402  (read_r5 runs nothing without argv)

rng = np.random.default_rng(1)
for out in sys.argv[1:]:
    for seed in (0, 1):
        j = load(f"{out}/fold_000_seed_{seed}")
        ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        days = j["time"].dt.floor("D").to_numpy()
        r5 = fwd(j, 5)
        rel5 = r5 - pd.Series(r5).groupby(ts).transform("mean").to_numpy()
        s = np.exp(j["y_close_difficulty"].to_numpy())
        wgt = np.clip(s.mean() / s, 0.2, 5.0)
        lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        m = p[:, 0] - p[:, 1]
        print(f"== {out.split('/')[-2]} seed {seed}: margin p_long - p_short sd {m.std():.3f}, corr with mu "
              f"{pd.Series(m).corr(j['mu'], method='spearman'):+.3f}")
        for q in (0.01, 0.05, 0.10, 0.20, 0.50):
            th = np.quantile(np.abs(m), 1 - q)
            side = np.where(np.abs(m) >= th, np.sign(m), 0.0)
            # per timestamp: the same rule inside each timestamp (top q of |margin| per time)
            rk = pd.Series(np.abs(m)).groupby(ts).rank(pct=True).to_numpy()
            side_t = np.where(rk > 1 - q, np.sign(m), 0.0)
            n, nl = int((side != 0).sum()), int((side > 0).sum())
            rs = np.where(rng.random(len(j)) < n / len(j), np.where(rng.random(len(j)) < nl / max(n, 1), 1.0, -1.0), 0)
            print(f"  top {q:4.0%} global  long {nl / max(n, 1):.2f} {side_book(side, rel5, wgt, days)}")
            print(f"  top {q:4.0%} per-time        {side_book(side_t, rel5, wgt, days)}")
            print(f"     random same size/long share {side_book(rs, rel5, wgt, days)[:60]}")
