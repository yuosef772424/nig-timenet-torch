"""H22: is M2's selective edge the risk tilt? Select the top 5 % |margin| inside each risk tercile of the timestamp
(equal risk exposure), relative, risk-sized, 5-bar, maker. Also the share of the selective book in each tercile."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd
from read_r5 import load, side_book

for seed in (0, 1):
    j = load(f"{sys.argv[1]}/fold_000_seed_{seed}")
    ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    days = j["time"].dt.floor("D").to_numpy()
    r5 = fwd(j, 5)
    rel5 = r5 - pd.Series(r5).groupby(ts).transform("mean").to_numpy()
    s = np.exp(j["y_close_difficulty"].to_numpy())
    w = np.clip(s.mean() / s, 0.2, 5.0)
    lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    m = p[:, 0] - p[:, 1]
    band = np.ceil(pd.Series(s).groupby(ts).rank(pct=True).to_numpy() * 3).clip(1, 3)
    key = pd.Series(ts).astype(str) + "_" + pd.Series(band).astype(str)
    rk_band = pd.Series(np.abs(m)).groupby(key.to_numpy()).rank(pct=True).to_numpy()
    rk_all = pd.Series(np.abs(m)).groupby(ts).rank(pct=True).to_numpy()
    sel_all = np.where(rk_all > 0.95, np.sign(m), 0.0)
    print(f"== seed {seed}: selective book share by risk tercile (1 low .. 3 high): "
          + " ".join(f"{b:.0f}:{np.mean(band[sel_all != 0] == b):.2f}" for b in (1, 2, 3)))
    print(f"   top 5% per time (as round 6)       {side_book(sel_all, rel5, w, days)}")
    for b in (1, 2, 3):
        sd = np.where((rk_band > 0.95) & (band == b), np.sign(m), 0.0)
        print(f"   top 5% inside tercile {b}            {side_book(sd, rel5, w, days)}")
    sd = np.where(rk_band > 0.95, np.sign(m), 0.0)
    print(f"   top 5% inside each tercile (pooled) {side_book(sd, rel5, w, days)}")
