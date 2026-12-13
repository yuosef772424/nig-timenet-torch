"""Round P0-3b (PREREGISTERED.md, "Round P0-3b"): E5's shared tail days, by leg and by the market's move.
Usage: tail_days.py OUT_A OUT_B   (the seeds of both out folders, margins averaged: the ensemble). A description."""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

TAIL = 0.05


def main(a, b):
    runs, folds = runs_and_folds(a, b)
    key = ["time", "coin"]
    rows = []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rel = centred(fwd(j, 5), ts)
        side = sides(m, ts, "split")
        long_ = day_pnl(j, np.where(side > 0, side, 0.0), s, rel, RT)
        short = day_pnl(j, np.where(side < 0, side, 0.0), s, rel, RT)
        bar = pd.DataFrame({"ts": ts, "r": j["y_ret"].to_numpy()}).groupby("ts")["r"]
        mk = pd.DataFrame({"mkt": bar.mean(), "disp": bar.std()})
        day = mk.groupby(pd.to_datetime(mk.index).floor("D")).agg(mkt=("mkt", "sum"), disp=("disp", "mean"))
        f = pd.DataFrame({"long": long_, "short": short}).fillna(0.0).join(day, how="left")
        f["fold"] = fold
        rows.append(f)
    d = pd.concat(rows).sort_index()
    d = d[~d.index.duplicated()]
    d["both"] = d["long"] + d["short"]
    for c in ("mkt", "disp"):
        d[f"prev_{c}"] = d[c].shift(1)
    d["prev_abs"] = d["prev_mkt"].abs()
    cut = d["both"].quantile(TAIL)
    tail = d["both"] <= cut
    print(f"== {len(runs)} runs, {len(folds)} folds, {len(d)} days | tail = worst {TAIL:.0%} (<= {cut:+.4f}), "
          f"{int(tail.sum())} days, {d.loc[tail, 'both'].sum() / d['both'][d['both'] < 0].sum():.0%} of all losing")
    tl = d.loc[tail]
    lo, sh = tl["long"].sum() / tl["both"].sum(), tl["short"].sum() / tl["both"].sum()
    print(f"   tail loss by leg: long {lo:.0%} short {sh:.0%}"
          f" | days where the short leg lost more: {(tl['short'] < tl['long']).mean():.0%}")
    print(f"   market day move: tail mean {tl['mkt'].mean() * 100:+.2f}% (up on {(tl['mkt'] > 0).mean():.0%}) | rest "
          f"{d.loc[~tail, 'mkt'].mean() * 100:+.2f}% | dispersion tail {tl['disp'].mean() * 100:.2f}% rest "
          f"{d.loc[~tail, 'disp'].mean() * 100:.2f}%")
    print(f"   corr with the market's day move: long {d['long'].corr(d['mkt']):+.2f} "
          f"short {d['short'].corr(d['mkt']):+.2f}"
          f" both {d['both'].corr(d['mkt']):+.2f}")
    for c in ("prev_mkt", "prev_abs", "prev_disp"):
        q = pd.qcut(d[c], 5, labels=False, duplicates="drop")
        g = d.groupby(q)
        print(f"== tail rate by quintile of {c} (base {tail.mean():.1%}): "
              + " ".join(f"Q{int(k) + 1} {tail[q == k].mean():.1%} (mean both {g['both'].mean()[k] * 100:+.2f}%)"
                         for k in sorted(q.dropna().unique())))
    print("== the 15 worst days")
    for t, r in d.nsmallest(15, "both").iterrows():
        print(f"  {t.date()} {r['fold']} both {r['both'] * 100:+.2f} long {r['long'] * 100:+.2f} short "
              f"{r['short'] * 100:+.2f} | mkt {r['mkt'] * 100:+.2f} disp {r['disp'] * 100:.2f} | prev mkt "
              f"{r['prev_mkt'] * 100:+.2f} disp {r['prev_disp'] * 100:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
