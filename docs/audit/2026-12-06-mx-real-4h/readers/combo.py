"""Round 17k (PREREGISTERED.md, "Round 17k"): drawdown control on capital: a mix of E5 maker and K10 taker, and a
causal volatility target. Usage: combo.py DAYS.parquet NETTED.txt"""
import re
import sys

import numpy as np
import pandas as pd
from account import block_ci, drawdown

PARTS = {"E5": "E5_rel_mark_net_0.0004", "K10": "K10_rel_mark_net_0.0016"}


def exposures(txt):
    out = {}
    for ln in open(txt):
        m = re.search(r"check (\S+)\s.*mean gross exposure ([\d.]+)", ln)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def vol_target(v):
    s30 = v.rolling(30, min_periods=20).std().shift(1)
    star = s30.expanding().median()
    return v * np.minimum(2.0, star / s30).fillna(1.0)


def report(name, series):
    pooled = pd.concat(series)
    lo, hi = block_ci(series)
    dd = drawdown(pooled.to_numpy())
    month = pooled.groupby(pd.to_datetime(pooled.index).to_period("M")).sum()
    calmar = pooled.mean() * 365 / dd if dd > 0 else np.inf
    print(f"  {name:14s} day {pooled.mean() * 100:+.3f}% [block90 {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(s.mean() > 0 for s in series)}/{len(series)} | year {pooled.mean() * 365 * 100:+.0f}% maxDD "
          f"{dd * 100:.1f}% Calmar {calmar:.2f} | worst month {month.min() * 100:+.1f}% months>0 "
          f"{(month > 0).mean():.2f}", flush=True)


def main(days, txt):
    d = pd.read_parquet(days)
    ex = exposures(txt)
    books = {}
    for tag, key in PARTS.items():
        g = d[d["key"] == key]
        books[tag] = {f: x.groupby("day")["pnl"].sum() / ex[key.split("_mark")[0]] for f, x in g.groupby("fold")}
    folds = sorted(books["E5"])
    mix = {}
    for f in folds:
        a, b = books["E5"][f], books["K10"][f]
        idx = a.index.union(b.index)
        a, b = a.reindex(idx, fill_value=0.0), b.reindex(idx, fill_value=0.0)
        books["E5"][f], books["K10"][f] = a, b
        mix[f] = 0.5 * a + 0.5 * b
    books["M"] = mix
    allc = pd.concat([books["E5"][f] for f in folds]).corr(pd.concat([books["K10"][f] for f in folds]))
    print(f"== day correlation E5 maker / K10 taker {allc:+.3f} (per capital: E5 / {ex['E5_rel']}, "
          f"K10 / {ex['K10_rel']})")
    for tag in ("E5", "K10", "M"):
        report(tag, [books[tag][f] for f in folds])
    for tag in ("E5", "K10", "M"):
        # the volatility estimate runs over the pooled day sequence, so a fold starts with the last fold's history
        pooled = pd.concat([books[tag][f] for f in folds])
        vt = vol_target(pooled.reset_index(drop=True))
        sizes = np.cumsum([0] + [len(books[tag][f]) for f in folds])
        report(f"V({tag})", [pd.Series(vt.iloc[sizes[i]:sizes[i + 1]].to_numpy(), index=books[tag][f].index)
                             for i, f in enumerate(folds)])


if __name__ == "__main__":
    main(*sys.argv[1:3])
