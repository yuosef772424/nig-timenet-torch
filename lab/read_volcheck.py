"""TOKNORM check (after the rule): is the small TOKLM arms' rank IC the low-volatility effect? Rank IC of the score,
the predicted spread and vol42 against fwd5, and the score's rank correlation with the spread and vol42, from the
saved predictions in lab_runs (pooled over folds 0-6, correlations inside each timestamp, then averaged)."""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build  # noqa: E402
from toklm_v3 import RUNS  # noqa: E402

ARMS = ["toklm_v3_scale_seed0", "toklm_v3_scale_coin_seed0", "toklm_v3_scale_trail_seed0", "toklm_v3_seed0"]


def ic(df: pd.DataFrame, a: str, b: str) -> float:
    r = df.groupby("time")[[a, b]].rank()
    r["time"] = df["time"]
    return float(r.groupby("time").apply(lambda g: g[a].corr(g[b]), include_groups=False).mean())


d = build()[["time", "coin", "fwd5", "vol42"]]
for arm in ARMS:
    x = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{RUNS}/{arm}/fold_*/preds.parquet"))])
    x = x.merge(d, on=["time", "coin"]).dropna(subset=["mu", "sd", "fwd5", "vol42"])
    print(f"{arm}: IC5(mu) {ic(x, 'mu', 'fwd5'):+.4f} | IC5(sd) {ic(x, 'sd', 'fwd5'):+.4f} | IC5(vol42) "
          f"{ic(x, 'vol42', 'fwd5'):+.4f} | mu~sd {ic(x, 'mu', 'sd'):+.3f} | mu~vol42 {ic(x, 'mu', 'vol42'):+.3f}",
          flush=True)
