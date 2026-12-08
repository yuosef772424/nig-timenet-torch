"""Round 6 concentration reading (a description, not pre-registered): where does the book's profit sit by coin, and
does a coin's edge repeat from one fold to the next?
Per fold (round 6's relative book: top 5 % by |margin|, risk-sized, 5-bar, maker 0.0004 x w):
- coins traded, the 5 most traded (trades, net P&L sum), the share of the fold's P&L from its best 3 coins, coins > 0;
- rho_prev: Spearman, over coins traded in both, of the per-coin mean P&L in this fold against the previous fold.
Books, pooled over folds like read_r6 (day P&L, 90 % bootstrap):
- "cap1": at most one trade per coin per day, the day's FIRST (causal; a first version kept the day's largest |margin|,
  which is known only after the day ends: hindsight, its result is void);
- "prev+": fold k trades only the coins whose book summed > 0 over folds 0..k-1 (known before fold k starts; fold 0
  is left out); "prev-" the others. A coin edge that repeats makes prev+ > prev-.
- "rel" on folds 1..6, the comparison for prev+ / prev-.
Usage: conc_r6.py OUT_DIR [OUT_DIR ...]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd  # noqa: E402
from read_r5 import load  # noqa: E402

RT, Q = 0.0004, 0.05


def seeds_of(out):
    """The seeds that have fold folders under OUT_DIR (0 / 1 for most arms, 2 / 3 for W2b)."""
    return sorted({int(d.rsplit("_seed_", 1)[1]) for d in glob.glob(f"{out}/fold_*_seed_*")})



def boot_ci(day_vals, n=2000, seed=0):
    """read_r6's interval (read_r6 runs its reading on import, so it is not imported)."""
    r = np.random.default_rng(seed)
    v = np.asarray(day_vals)
    return np.quantile(v[r.integers(0, len(v), (n, len(v)))].mean(1), [0.05, 0.95])


def fold_book(d):
    j = load(d)
    ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    r5 = fwd(j, 5)
    rel5 = r5 - pd.Series(r5).groupby(ts).transform("mean").to_numpy()
    s = np.exp(j["y_close_difficulty"].to_numpy())
    w = np.clip(s.mean() / s, 0.2, 5.0)
    lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    m = p[:, 0] - p[:, 1]
    rk = pd.Series(np.abs(m)).groupby(ts).rank(pct=True).to_numpy()
    side = np.where(rk > 1 - Q, np.sign(m), 0.0)
    sel = (side != 0) & np.isfinite(rel5)
    b = pd.DataFrame({"coin": j["coin"].to_numpy()[sel], "day": j["time"].dt.floor("D").to_numpy()[sel],
                      "t": j["time"].to_numpy()[sel],
                      "am": np.abs(m)[sel], "pnl": w[sel] * (side[sel] * rel5[sel] - RT)})
    return b


def pooled_line(name, parts):
    if not parts:
        return
    day = pd.concat(parts)
    lo, hi = boot_ci(day.to_numpy())
    print(f"  pooled {name:5s}: day P&L mean {day.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] "
          f"days {len(day)} winning days {(day > 0).mean():.2f}")


for out in sys.argv[1:]:
    for seed in seeds_of(out):
        dirs = [d for d in sorted(glob.glob(f"{out}/fold_*_seed_{seed}"))
                if glob.glob(f"{d}/panel_frame_test.parquet")]
        print(f"== {out.rstrip('/').split('/')[-2]} seed {seed}: {len(dirs)} folds")
        books = [fold_book(d) for d in dirs]
        pooled = {k: [] for k in ("cap1", "rel1-6", "prev+", "prev-")}
        past = pd.Series(dtype=float)
        prev_mean = None
        for k, (d, b) in enumerate(zip(dirs, books, strict=True)):
            by = b.groupby("coin")["pnl"]
            sums, cnt, mean = by.sum(), by.size(), by.mean()
            top = cnt.sort_values(ascending=False).head(5)
            best3 = sums.nlargest(3).sum() / sums.sum() if sums.sum() > 0 else np.nan
            rho = np.nan
            if prev_mean is not None:
                both = mean.index.intersection(prev_mean.index)
                if len(both) >= 5:
                    rho = pd.Series(mean[both]).rank().corr(pd.Series(prev_mean[both]).rank())
            print(f"  {d.split('/')[-1]}: coins {len(cnt)} > 0 {int((sums > 0).sum())} | best3 share {best3:+.2f} | "
                  f"rho_prev {rho:+.2f} | most traded: "
                  + ", ".join(f"{c} {n} {sums[c] * 100:+.1f}%" for c, n in top.items()))
            cap = b.sort_values("t").drop_duplicates(["coin", "day"])
            pooled["cap1"].append(cap.groupby("day")["pnl"].sum())
            if k:
                good = set(past[past > 0].index)
                pooled["rel1-6"].append(b.groupby("day")["pnl"].sum())
                for name, keep in (("prev+", b["coin"].isin(good)), ("prev-", ~b["coin"].isin(good))):
                    if keep.any():
                        pooled[name].append(b[keep].groupby("day")["pnl"].sum())
            past = past.add(sums, fill_value=0.0)
            prev_mean = mean
        for name, parts in pooled.items():
            pooled_line(name, parts)
