"""Round 6 streak reading (a description, not pre-registered): is the book's edge in new signals or in signals that
persist? Causal: a trade's streak is the number of consecutive previous 4 h bars (exactly 4 h apart) at which the same
coin was already in round 6's book on the same side, known at t.
Prints the mean net P&L per trade by streak (relative, absolute, unit size) and the pooled day P&L (90 % bootstrap,
folds above 0) of all trades, of new entries (streak 0) and of streak >= 1 / >= 2.
Usage: streak_r6.py OUT_DIR [OUT_DIR ...]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd  # noqa: E402
from read_r5 import load  # noqa: E402

RT, Q = 0.0004, 0.05
FOUR_H = np.timedelta64(4, "h")


def seeds_of(out):
    """The seeds that have fold folders under OUT_DIR (0 / 1 for most arms, 2 / 3 for W2b)."""
    return sorted({int(d.rsplit("_seed_", 1)[1]) for d in glob.glob(f"{out}/fold_*_seed_*")})



def boot(v, n=2000):
    r = np.random.default_rng(0)
    v = np.asarray(v)
    return np.quantile(v[r.integers(0, len(v), (n, len(v)))].mean(1), [0.05, 0.95])


def streaks(coin, t, side):
    """Per row (sorted by coin, time): consecutive previous picks of the same coin and side, -1 where not picked."""
    st = np.full(len(coin), -1)
    run = 0
    for i in range(len(coin)):
        if side[i] == 0:
            run = 0
            continue
        cont = i and coin[i] == coin[i - 1] and t[i] - t[i - 1] == FOUR_H and side[i] == side[i - 1]
        run = run + 1 if cont else 0
        st[i] = run
    return st


def fold_trades(d):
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
    f = pd.DataFrame({"coin": j["coin"].to_numpy(), "t": j["time"].to_numpy(), "side": side,
                      "rel": w * (side * rel5 - RT), "abs": w * (side * r5 - RT), "unit": side * rel5 - RT,
                      "ok": np.isfinite(rel5)}).sort_values(["coin", "t"], kind="stable")
    f["streak"] = streaks(f["coin"].to_numpy(), f["t"].to_numpy(), f["side"].to_numpy())
    f = f[(f.side != 0) & f.ok].copy()
    f["day"] = pd.to_datetime(f["t"]).dt.floor("D")
    f["fold"] = os.path.basename(d)
    return f


for out in sys.argv[1:]:
    for seed in seeds_of(out):
        dirs = [d for d in sorted(glob.glob(f"{out}/fold_*_seed_{seed}")) if glob.glob(f"{d}/panel_frame_test.parquet")]
        if not dirs:
            continue
        f = pd.concat([fold_trades(d) for d in dirs])
        print(f"== {out.rstrip('/').split('/')[-2]} seed {seed}: {len(dirs)} folds, trades {len(f)}")
        g = f.groupby(f.streak.clip(upper=5))[["rel", "abs", "unit"]].mean() * 100
        g.insert(0, "n", f.groupby(f.streak.clip(upper=5)).size())
        print("  mean net % per trade by streak (5 = 5 or more)")
        print(g.round(3).to_string())
        for name, keep in (("all", f.streak >= 0), ("new (streak 0)", f.streak == 0), ("streak>=1", f.streak >= 1),
                           ("streak>=2", f.streak >= 2)):
            x = f[keep]
            for col in ("rel", "abs"):
                day = x.groupby("day")[col].sum()
                lo, hi = boot(day.to_numpy())
                fp = sum(x[x.fold == k][col].mean() > 0 for k in x.fold.unique())
                print(f"  {name:15s} {col}: day {day.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] "
                      f"folds>0 {fp}/{x.fold.nunique()} trades {len(x)}")
