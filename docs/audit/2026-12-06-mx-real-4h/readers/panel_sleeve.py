"""Round 17b (PREREGISTERED.md, "Round 17b"): the panel (`panel-rolling-001`) as a second book beside Y365's split.
Usage: panel_sleeve.py Y365_OUT Y365B_OUT PANEL_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import boot_ci, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import TAKER, centred, panel_scores
from read_r5 import load


def summary(name, per_fold):
    v = pd.concat(per_fold)
    lo, hi = boot_ci(v.to_numpy())
    sharpe = v.mean() / v.std()
    print(f"  {name:10s} {v.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(f.mean() > 0 for f in per_fold)}/{len(per_fold)} day sharpe {sharpe:.3f} | per fold "
          + " ".join(f"{f.mean() * 100:+.2f}" for f in per_fold))
    return v


def main(a, b, panel_out):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    panels = {s: panel_scores(panel_out, s) for s in (0, 1)}
    keys = ("split", "P", "H", "P_taker")
    day = {k: [[None] * len(runs) for _ in folds] for k in keys}
    for f, fold in enumerate(folds):
        for i, (o, seed) in enumerate(runs):
            j = load(f"{o}/{fold}_seed_{seed}")
            ts, s = j["time"].to_numpy(), np.exp(j["y_close_difficulty"].to_numpy())
            rel5 = centred(fwd(j, 5), ts)
            pmu = j[["time", "coin"]].merge(panels[seed % 2], on=["time", "coin"], how="left")["pmu"].to_numpy()
            has = np.isfinite(pmu)
            psc = np.where(has, pmu - pd.Series(np.where(has, pmu, np.nan)).groupby(ts).transform("mean").to_numpy(),
                           np.nan)
            ps = np.where(has, sides(np.nan_to_num(psc), ts, "split"), 0.0)
            ps = np.where(has & np.isfinite(psc), ps, 0.0)
            sp = day_pnl(j, sides(margin(j), ts, "split"), s, rel5)
            pp = day_pnl(j, ps, s, rel5)
            day["split"][f][i], day["P"][f][i] = sp, pp
            day["H"][f][i] = pd.concat([sp, pp], axis=1).fillna(0.0).mul(0.5).sum(axis=1)
            day["P_taker"][f][i] = day_pnl(j, ps, s, rel5, TAKER)
            print(f"  {fold} seed {seed}: P trades {int((ps != 0).sum())} split {sp.mean() * 100:+.3f}% "
                  f"P {pp.mean() * 100:+.3f}%", flush=True)
    print(f"== pooled avg{len(runs)}")
    pooled = {}
    for k in keys:
        per_fold = [pd.concat(day[k][f], axis=1).fillna(0.0).mean(axis=1) for f in range(len(folds))]
        pooled[k] = (summary(k, per_fold), per_fold)
    both = pd.concat([pooled["split"][0], pooled["P"][0]], axis=1).fillna(0.0)
    per = [pd.concat([pooled["split"][1][f], pooled["P"][1][f]], axis=1).fillna(0.0).corr().iloc[0, 1]
           for f in range(len(folds))]
    print(f"  day corr split vs P: pooled {both.corr().iloc[0, 1]:+.3f} | per fold "
          + " ".join(f"{c:+.2f}" for c in per))


if __name__ == "__main__":
    main(*sys.argv[1:4])
