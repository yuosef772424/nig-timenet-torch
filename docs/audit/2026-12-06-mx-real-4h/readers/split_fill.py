"""Round 17c (PREREGISTERED.md, "Round 17c"): split's maker fills against its misses, on Y365's four seeds.
Usage: split_fill.py Y365_OUT Y365B_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import boot_ci, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import centred
from read_r5 import load

FILL = 0.0005


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    keys = ("split", "fill", "miss")
    day = {k: [[None] * len(runs) for _ in folds] for k in keys}
    gross = {k: [] for k in keys}
    for f, fold in enumerate(folds):
        for i, (o, seed) in enumerate(runs):
            j = load(f"{o}/{fold}_seed_{seed}")
            ts, s = j["time"].to_numpy(), np.exp(j["y_close_difficulty"].to_numpy())
            rel5 = centred(fwd(j, 5), ts)
            side = sides(margin(j), ts, "split")
            filled = np.where(side > 0, j["fut_low"].to_numpy() <= -FILL, j["fut_high"].to_numpy() >= FILL)
            books = {"split": side, "fill": np.where(filled, side, 0.0), "miss": np.where(filled, 0.0, side)}
            for k, sd in books.items():
                day[k][f][i] = day_pnl(j, sd, s, rel5)
                ok = (sd != 0) & np.isfinite(rel5)
                gross[k].append(sd[ok] * rel5[ok])
            n = (side != 0).sum()
            print(f"  {fold} seed {seed}: fill share {(books['fill'] != 0).sum() / max(n, 1):.2f} | "
                  + " ".join(f"{k} {day[k][f][i].mean() * 100:+.3f}%" for k in keys), flush=True)
    print(f"== pooled avg{len(runs)}")
    for k in keys:
        per_fold = [pd.concat(day[k][f], axis=1).fillna(0.0).mean(axis=1) for f in range(len(folds))]
        v = pd.concat(per_fold)
        lo, hi = boot_ci(v.to_numpy())
        g = np.concatenate(gross[k])
        print(f"  {k:6s} {v.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
              f"{sum(x.mean() > 0 for x in per_fold)}/{len(folds)} | per fold "
              + " ".join(f"{x.mean() * 100:+.2f}" for x in per_fold)
              + f" | gross/trade {g.mean() * 100:+.3f}% n {len(g)}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
