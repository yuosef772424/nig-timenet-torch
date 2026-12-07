"""Round 17d (PREREGISTERED.md, "Round 17d"): the four Y365 seeds as one model (margin averaged), and the panel's
reversal body as a book of its own. Usage: ens_books.py Y365_OUT Y365B_OUT PANEL_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import TAKER, centred, panel_scores
from read_r5 import load

HOLDS = (5, 10, 20)


def body(sc, ts, q=0.20):
    r = pd.Series(sc).groupby(ts).rank(pct=True).to_numpy()
    return np.where(np.isfinite(sc), np.where(r > 1 - q, 1.0, np.where(r <= q, -1.0, 0.0)), 0.0)


def line(name, per_fold):
    v = pd.concat(per_fold)
    lo, hi = boot_ci(v.to_numpy())
    print(f"  {name:16s} {v.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(f.mean() > 0 for f in per_fold)}/{len(per_fold)} sharpe {v.mean() / v.std():.3f} | per fold "
          + " ".join(f"{f.mean() * 100:+.2f}" for f in per_fold), flush=True)
    return v


def main(a, b, panel_out):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    panel = panel_scores(panel_out, 0)
    day, gross = {}, {}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        key = ["time", "coin"]
        j = tabs[0]
        ms = [t[key].assign(m=margin(t)).set_index(key)["m"] for t in tabs]
        m = pd.concat(ms, axis=1).mean(axis=1).reindex(pd.MultiIndex.from_frame(j[key])).to_numpy()
        ts, s = j["time"].to_numpy(), np.exp(np.mean([t["y_close_difficulty"].to_numpy() for t in tabs], axis=0))
        side = sides(m, ts, "split")
        pmu = j[key].merge(panel, on=key, how="left")["pmu"].to_numpy()
        psc = pmu - pd.Series(pmu).groupby(ts).transform("mean").to_numpy()
        rside = body(psc, ts)
        for k in HOLDS:
            rk = centred(fwd(j, k), ts)
            for c in (RT, TAKER):
                day.setdefault(f"E{k}_{c}", []).append(day_pnl(j, side, s, rk, c) * 5 / k)
            ok = (side != 0) & np.isfinite(rk)
            gross.setdefault(f"E{k}", []).append(side[ok] * rk[ok])
            day.setdefault(f"R{k}_{RT}", []).append(day_pnl(j, rside, s, rk) * 5 / k * 0.025 / 0.20)
            okr = (rside != 0) & np.isfinite(rk)
            gross.setdefault(f"R{k}", []).append(rside[okr] * rk[okr])
        print(f"== {fold}: rows {len(j)} E trades {(side != 0).sum()} R trades {(rside != 0).sum()}", flush=True)
    print("== pooled (E = the four seeds' margins averaged; R = the panel's reversal body)")
    out = {k: line(k, v) for k, v in day.items()}
    for k, v in gross.items():
        g = np.concatenate(v)
        print(f"  gross/trade {k:4s} {g.mean() * 100:+.3f}% n {len(g)}")
    for k in HOLDS:
        e, r = out[f"E{k}_{RT}"], out[f"R{k}_{RT}"]
        both = pd.concat([e, r], axis=1).fillna(0.0)
        print(f"  hold {k}: day corr E vs R {both.corr().iloc[0, 1]:+.3f}")
        per = [pd.concat([day[f"E{k}_{RT}"][i], day[f"R{k}_{RT}"][i]], axis=1).fillna(0.0).mean(axis=1)
               for i in range(len(folds))]
        line(f"E+R{k} half", per)


if __name__ == "__main__":
    main(*sys.argv[1:4])
