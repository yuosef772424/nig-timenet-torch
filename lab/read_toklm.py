"""TOKLM-V3 reading (after the rule): from the saved predictions (lab_runs/<arm>/fold_*/preds.parquet), per arm over
folds 0-6: the mean centred 5-bar return by prediction decile, the book's SR / day at k = 1 / 3 / 5, and the rank IC
per fold. Descriptive; the candidate rule was read from the training logs."""
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build  # noqa: E402
from run import book_days  # noqa: E402
from toklm_v3 import RUNS  # noqa: E402

d = build()[["time", "coin", "fwd5"]]
for arm in sorted(glob.glob(f"{RUNS}/*")):
    parts = []
    for f in sorted(glob.glob(f"{arm}/fold_*/preds.parquet")):
        p = pd.read_parquet(f)[["time", "coin", "mu"]]
        p["fold"] = int(f.split("fold_")[1].split("/")[0])
        parts.append(p)
    if not parts:
        continue
    x = pd.concat(parts).merge(d, on=["time", "coin"]).dropna()
    x["yc"] = x["fwd5"] - x.groupby("time")["fwd5"].transform("mean")
    x["dec"] = x.groupby("time")["mu"].rank(pct=True).mul(10).clip(upper=9.999).astype(int)
    dec = x.groupby("dec")["yc"].mean() * 100
    srs = {k: (lambda b: b.mean() / b.std())(pd.concat([book_days(g["mu"].to_numpy(), g, 5, k)
                                                        for _, g in x.groupby("fold")])) for k in (1, 3, 5)}
    print(f"{os.path.basename(arm)}: decile % " + " ".join(f"{v:+.3f}" for v in dec.to_numpy()) +
          " | book SR/day " + " ".join(f"k{k} {v:+.4f}" for k, v in srs.items()), flush=True)
