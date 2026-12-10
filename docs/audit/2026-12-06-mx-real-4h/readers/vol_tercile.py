"""Round XE's failure reading (PREREGISTERED.md, "Round XE"): E5 by the market's volatility tercile.
Usage: vol_tercile.py A_OUT [A_OUT ...] -- B_OUT [B_OUT ...]   (A = the arm, B = the reference, e.g. XEx4 -- s8x4)
Each group: four seeds' margins averaged, E5 split book (maker, centred 5-bar move, model sizing), per day.
The market's volatility of a day: the cross-coin mean |1-bar return| over the 84 bars (14 days) before the day's first
bar (causal; the router's NATR_14 tercile is per row, this is its day-level stand-in). The tercile edges are taken
over all test days of the reference group, so both groups are cut at the same edges. Information only.
Printed per tercile and group: days, P&L per day (ens scale: the day sum of the trades), folds > 0 (folds with days
in the tercile), gross per trade, hit rate, long share, and the arm minus the reference on the shared days.
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds


def market_vol(j):
    """Per day: the mean |y_ret| across coins, over the 84 timestamps before the day's first one."""
    a = j.assign(a=j["y_ret"].abs()).groupby("time")["a"].mean().sort_index()
    trail = a.rolling(84, min_periods=42).mean().shift(1)
    return trail.groupby(trail.index.floor("D")).first()


def group(outs):
    runs, folds = runs_and_folds(*outs)
    key = ["time", "coin"]
    rows, vols = [], []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rel = centred(fwd(j, 5), ts)
        side = sides(m, ts, "split")
        w = np.clip(s.mean() / s, 0.2, 5.0)
        sel = (side != 0) & np.isfinite(rel)
        rows.append(pd.DataFrame({"fold": fold, "day": j["time"].dt.floor("D").to_numpy()[sel],
                                  "pnl": w[sel] * (side[sel] * rel[sel] - RT), "gross": side[sel] * rel[sel],
                                  "long": side[sel] > 0}))
        vols.append(market_vol(j))
    return pd.concat(rows), pd.concat(vols).groupby(level=0).first(), len(runs)


def main(argv):
    cut = argv.index("--")
    (ta, va, na), (tb, vb, nb) = group(argv[:cut]), group(argv[cut + 1:])
    vol = vb.combine_first(va).dropna()
    edges = vol.quantile([1 / 3, 2 / 3]).to_numpy()
    terc = pd.Series(np.digitize(vol.to_numpy(), edges), index=vol.index)
    print(f"== market volatility edges (mean |1-bar return|, 14 days before the day): {edges[0] * 100:.3f}% "
          f"{edges[1] * 100:.3f}% | A {na} runs, B {nb} runs")
    day = {}
    for name, t in (("A", ta), ("B", tb)):
        t = t.assign(terc=t["day"].map(terc))
        d = t.groupby(["fold", "day"])["pnl"].sum().reset_index()
        d["terc"] = d["day"].map(terc)
        day[name] = d.set_index(["fold", "day"])["pnl"]
        for k in range(3):
            dk, tk = d[d["terc"] == k], t[t["terc"] == k]
            if not len(dk):
                continue
            pf = dk.groupby("fold")["pnl"].mean()
            print(f"  {name} vol tercile {k}: days {len(dk):4d} {dk['pnl'].mean() * 100:+.3f}%/day folds>0 "
                  f"{(pf > 0).sum()}/{len(pf)} | gross/trade {tk['gross'].mean() * 100:+.3f}% hit "
                  f"{(tk['gross'] > 0).mean():.2f} long {tk['long'].mean():.2f} n {len(tk)}", flush=True)
    both = pd.concat(day, axis=1).fillna(0.0).reset_index()
    both["terc"] = both["day"].map(terc)
    for k in range(3):
        b = both[both["terc"] == k]
        diff = b["A"] - b["B"]
        print(f"  A - B, tercile {k}: {diff.mean() * 100:+.3f}%/day on {len(b)} days, A better on "
              f"{(diff > 0).mean():.2f} of them")


if __name__ == "__main__":
    main(sys.argv[1:])
