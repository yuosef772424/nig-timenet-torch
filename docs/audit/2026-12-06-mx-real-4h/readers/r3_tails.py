"""Round R3t (PREREGISTERED.md, "Round R3t"): does R3 rank the middle and lose the tails? Information only.
Usage: r3_tails.py A_OUT [A_OUT ...] -- B_OUT [B_OUT ...]   (A = R3x4, B = the reference s8x4)
Each group: four seeds' margins averaged. Per timestamp, the coins are bucketed by the margin's rank:
bottom 2.5 %, 2.5-10 %, 10-30 %, 30-70 %, 70-90 %, 90-97.5 %, top 2.5 % (the two ends cut as E5 cuts them, by the
rank of -m and of m above 0.975, so they are E5's pools whatever the sign of m). Printed:
1. per bucket, the mean 5-bar move centred on the mean (rel, what E5 earns) and on R3's training label
   ("robust": minus the median, clipped at 3 x the median |centred move|, minus the mean of the clipped values);
2. E5 (split, maker, ens scale) graded on rel and on the robust label;
3. per leg of E5 on rel: hit, mean win, mean loss, win / loss, and the share of the leg's loss that comes from trades
   whose |move - median| exceeds 3 x the timestamp's median |move - median| (the moves the label clipped).
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import day_pnl, sides
from c1d_sides import show
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

EDGES = [0.0, 0.025, 0.10, 0.30, 0.70, 0.90, 0.975, 1.0001]
NAMES = ["bot2.5", "2.5-10", "10-30", "30-70", "70-90", "90-97.5", "top2.5"]


def robust(raw, ts):
    s = pd.Series(raw)
    r = raw - s.groupby(ts).transform("median").to_numpy()
    lim = 3.0 * pd.Series(np.abs(r)).groupby(ts).transform("median").to_numpy()
    c = np.clip(r, -lim, lim)
    return c - pd.Series(c).groupby(ts).transform("mean").to_numpy(), np.abs(r) > lim


def group(name, outs):
    runs, folds = runs_and_folds(*outs)
    key = ["time", "coin"]
    rows, day, gross = [], {"rel": [], "robust": []}, {"rel": [], "robust": []}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        raw = fwd(j, 5)
        rel = centred(raw, ts)
        rob, tail = robust(raw, ts)
        side = sides(m, ts, "split")
        day["rel"].append(day_pnl(j, side, s, rel, RT))
        day["robust"].append(day_pnl(j, side, s, rob, RT))
        t = (side != 0) & np.isfinite(raw)
        gross["rel"].append(side[t] * rel[t])
        gross["robust"].append(side[t] * rob[t])
        rk = pd.Series(m).groupby(ts).rank(pct=True).to_numpy()
        down = pd.Series(-m).groupby(ts).rank(pct=True).to_numpy()
        b = np.digitize(rk, EDGES[1:-1], right=True)
        b = np.where(down > 0.975, 0, np.where(rk > 0.975, 6, np.clip(b, 1, 5)))   # the ends as E5 picks them
        rows.append(pd.DataFrame({"b": b, "rel": rel, "rob": rob,
                                  "side": side, "tail": tail}).dropna())
    f = pd.concat(rows, ignore_index=True)
    print(f"== {name}: {len(runs)} runs, {len(folds)} folds")
    g = f.groupby("b")
    for b, n in enumerate(NAMES):
        print(f"  margin {n:8s} rel {g['rel'].mean().get(b, np.nan) * 100:+.3f}%  robust label "
              f"{g['rob'].mean().get(b, np.nan) * 100:+.3f}%  n {g.size().get(b, 0)}")
    for k in ("rel", "robust"):
        show(f"E5 graded {k}", day[k], np.concatenate(gross[k]))
    for leg, sgn in (("long", 1.0), ("short", -1.0)):
        x = f[f["side"] == sgn]
        p = sgn * x["rel"]
        win, loss = p[p > 0], p[p <= 0]
        tl = -loss[x.loc[loss.index, "tail"]].sum() / -loss.sum() if len(loss) else np.nan
        print(f"  {leg:5s} leg: n {len(p)} hit {np.mean(p > 0):.2f} mean win {win.mean() * 100:+.3f}% mean loss "
              f"{loss.mean() * 100:+.3f}% w/l {win.mean() / -loss.mean():.2f} | loss share from clipped moves {tl:.2f}"
              f" (trades with a clipped move {x['tail'].mean():.2f})")


def main(argv):
    cut = argv.index("--")
    group("A", argv[:cut])
    group("B", argv[cut + 1:])


if __name__ == "__main__":
    main(sys.argv[1:])
