"""Round 13, post hoc, information only: how large a best-10-days share does PURE chance give a day series with the model's own mean, sd and length?
Usage: python real_cap_cond4.py OUT_DIR K     (OUT_DIR = the run's out folder; uses the Round 12 script's functions)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import real_long_book_test as m

out, k = Path(sys.argv[1]), int(sys.argv[2])
for seed in (0, 1):
    d = out / f"fold_000_seed_{seed}"
    test = m.load(d, "test")
    idx = m.cap_per_bar(test, m.grid_rows(test, 1.0), k)
    times = test["time"].to_numpy()
    days = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(times).floor("D"))))
    v = m.day_pnl(test, idx, test["rel"].to_numpy()[idx] - 2 * m.MAKER, k, days).to_numpy()
    mu, sd, n = v.mean(), v.std(), len(v)
    rng = np.random.default_rng(0)
    sh = []
    for _ in range(2000):
        x = rng.normal(mu, sd, n)
        s = np.sort(x)[::-1]
        if x.sum() > 0:
            sh.append(s[:10].sum() / x.sum())
    srt = np.sort(v)[::-1]
    print(json.dumps({"seed": seed, "k": k, "days": n, "days_with_trades": int((v != 0).sum()), "mean_pct": round(mu * 100, 4), "sd_pct": round(sd * 100, 4),
                      "t_stat_mean": round(mu / sd * np.sqrt(n), 2), "observed_best10_share": round(float(srt[:10].sum() / v.sum()), 2),
                      "gaussian_same_mean_sd_best10_share_median": round(float(np.median(sh)), 2), "q05_q95": [round(float(x), 2) for x in np.quantile(sh, [0.05, 0.95])]}))
