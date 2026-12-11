"""Round SZ (PREREGISTERED.md, "Round SZ"): E5's split-book trades of one ensemble, sized four ways, per capital (the
day P&L over the day's sum of sizes, as e5_long.py). S0 today's clip(mean(s) / s, 0.2, 5); S1 unit; S2 0.5 + the
percentile rank of the ensemble's mean sigma among the timestamp's trades; S3 the same with minus the mean
y_close_confidence. Maker judged, taker printed. Usage: sizing.py OUT [OUT ...]   (the folders hold one ensemble)"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import sides
from cs_heads import fold_frame
from e5_long import show, stats
from edge import fwd
from forest_merges import TAKER, centred
from runs import runs_and_folds

KEY = ["time", "coin"]
SIZES = ("S0", "S1", "S2", "S3")


def rank_size(v, side, ts):
    """0.5 + the percentile rank of v among the timestamp's taken rows (0 elsewhere)."""
    taken = side != 0
    r = pd.Series(np.where(taken, v, np.nan)).groupby(ts).rank(pct=True).to_numpy()
    return np.where(taken, 0.5 + np.nan_to_num(r, nan=0.5), 0.0)


def sizes(s, sigma, conf, side, ts):
    return {"S0": np.clip(s.mean() / s, 0.2, 5.0), "S1": np.ones(len(s)),
            "S2": rank_size(sigma, side, ts), "S3": rank_size(-conf, side, ts)}


def per_capital(j, side, w, ret, cost):
    sel = (side != 0) & np.isfinite(ret)
    days = j["time"].dt.floor("D").to_numpy()[sel]
    pnl = pd.Series(w[sel] * (side[sel] * ret[sel] - cost)).groupby(days).sum()
    return (pnl / pd.Series(w[sel]).groupby(days).sum()).sort_index()


def main(*outs):
    runs, folds = runs_and_folds(*outs)
    print(f"== runs {len(runs)} folds {len(folds)}", flush=True)
    cap = {(k, c): [] for k in SIZES for c in (RT, TAKER)}
    for fold in folds:
        tabs = [fold_frame(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])

        def mean_of(col, tabs=tabs, idx=idx):
            return np.mean([t.set_index(KEY)[col].reindex(idx).to_numpy(float) for t in tabs], axis=0)

        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(mean_of("y_close_difficulty"))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        sd = sides(m, ts, "split")
        ws = sizes(s, mean_of("sigma"), mean_of("y_close_confidence"), sd, ts)
        for k, w in ws.items():
            for c in (RT, TAKER):
                cap[(k, c)].append(per_capital(j, sd, w, rk, c))
        print(f"== {fold}: E5 trades {int((sd != 0).sum())}", flush=True)
    for c in (RT, TAKER):
        print(f"== per capital, cost {c} a trade ({'maker, judged' if c == RT else 'taker, printed'})")
        for k in SIZES:
            show(k, stats(cap[(k, c)]))


if __name__ == "__main__":
    main(*sys.argv[1:])
