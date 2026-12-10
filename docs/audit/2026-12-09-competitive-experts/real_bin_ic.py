"""Rank IC of a no-expert run's close mean inside the bins another (routed) run assigned to the same rows.
python real_bin_ic.py A0_OUT_DIR PICK_NPY_PREFIX LABEL   (A0_OUT_DIR holds fold_000_seed_*/; picks: PREFIX_s{seed}.npy)
The rows of the test window are the same in every run of the fold (same order in panel_frame_test.parquet)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.stats import metrics

out_dir, prefix, label = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for seed in (0, 1):
    p = pd.read_parquet(out_dir / f"fold_000_seed_{seed}" / "panel_frame_test.parquet")
    pick = np.load(f"{prefix}_s{seed}.npy")
    ts = pd.DatetimeIndex(p["time"]).asi8
    y, mu = p["y_ret"].to_numpy(np.float64), p["mu"].to_numpy(np.float64)
    res = {"label": label, "seed": seed, "pooled": float(metrics.rank_ic(y, mu, ts))}
    res["bins"] = {str(b): float(metrics.rank_ic(y[pick == b], mu[pick == b], ts[pick == b])) for b in np.unique(pick)}
    print(json.dumps(res), flush=True)
