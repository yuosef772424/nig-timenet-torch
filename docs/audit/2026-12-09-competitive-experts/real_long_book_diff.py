"""Round 12 information: the difference of the daily relative P&L (maker) of two runs' LONG top5% books, same days, common divisor.
python real_long_book_diff.py OUT_A OUT_B [P]   (each holds fold_000_seed_{0,1}/); prints mean(B - A) and its 5-day block bootstrap 90 % CI."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import real_long_book_test as m

a_dir, b_dir = Path(sys.argv[1]), Path(sys.argv[2])
P = int(sys.argv[3]) if len(sys.argv) > 3 else 20
for seed in (0, 1):
    ser = {}
    for lab, d in (("a", a_dir), ("b", b_dir)):
        t = m.load(d / f"fold_000_seed_{seed}", "test")
        idx = m.grid_rows(t, 1.0)
        rel = t["rel"].to_numpy()
        days = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(t["time"].to_numpy()).floor("D"))))
        ser[lab] = m.day_pnl(t, idx, rel[idx] - 2 * m.MAKER, P, days).to_numpy()
    diff = ser["b"] - ser["a"]
    rng = np.random.default_rng(seed)
    bm = [diff[m.moving_blocks(len(diff), rng)].mean() for _ in range(m.N_BOOT)]
    print(json.dumps({"seed": seed, "mean_day_a_pct": ser["a"].mean() * 100, "mean_day_b_pct": ser["b"].mean() * 100,
                      "mean_diff_b_minus_a_pct": diff.mean() * 100, "ci90_pct": [float(x) * 100 for x in np.quantile(bm, [0.05, 0.95])]}))
