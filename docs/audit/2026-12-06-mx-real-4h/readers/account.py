"""Round 17j (PREREGISTERED.md, "Round 17j"): the account curve of each line saved by netted.py: moving-block
bootstrap CI, max drawdown, worst month, days above 0. Usage: account.py DAYS.parquet [KEY_SUBSTRING ...]"""
import sys

import numpy as np
import pandas as pd

BLOCK = 10


def block_ci(series, n=2000, seed=0):
    """Moving-block bootstrap of the pooled mean, resampling blocks within each fold's series."""
    r = np.random.default_rng(seed)
    means = np.zeros(n)
    total = sum(len(s) for s in series)
    for s in series:
        v = s.to_numpy()
        nb = int(np.ceil(len(v) / BLOCK))
        starts = r.integers(0, max(len(v) - BLOCK, 0) + 1, (n, nb))
        idx = (starts[:, :, None] + np.arange(BLOCK)).reshape(n, -1)[:, :len(v)]
        means += v[np.minimum(idx, len(v) - 1)].sum(1)
    return np.quantile(means / total, [0.05, 0.95])


def drawdown(v):
    c = np.cumsum(v)
    return float((np.maximum.accumulate(np.concatenate([[0], c]))[1:] - c).max())


def main(path, *keys):
    d = pd.read_parquet(path)
    for key, g in d.groupby("key", sort=False):
        if keys and not any(k in key for k in keys):
            continue
        series = [x.sort_values("day").set_index("day")["pnl"] for _, x in g.groupby("fold")]
        pooled = pd.concat(series)
        lo, hi = block_ci(series)
        month = pooled.groupby(pd.to_datetime(pooled.index).to_period("M")).sum()
        dd_f = [drawdown(s.to_numpy()) for s in series]
        dd = drawdown(pooled.to_numpy())
        print(f"  {key:24s} {pooled.mean() * 100:+.3f}% [block90 {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
              f"{sum(s.mean() > 0 for s in series)}/{len(series)} | maxDD pooled {dd * 100:.1f}% "
              f"worst fold {max(dd_f) * 100:.1f}% | worst month {month.min() * 100:+.1f}% ({month.idxmin()}) "
              f"months>0 {(month > 0).mean():.2f} | days>0 {(pooled > 0).mean():.2f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
