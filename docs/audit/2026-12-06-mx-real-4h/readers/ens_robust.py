"""Round 17f (PREREGISTERED.md, "Round 17f"): robustness of the conviction filter K on the four-seed ensemble.
Usage: ens_robust.py Y365_OUT Y365B_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import day_pnl, sides
from edge import fwd
from ens_books import line
from forest_merges import TAKER, centred
from read_r5 import load

HOLDS = (10, 20)
DRAWS = 50


def conviction(m, side, times, days=30, q=0.5):
    """Keep a trade when |m| is above the q-quantile |m| of the book's trades in the trailing `days` (causal)."""
    taken = side != 0
    d = pd.DataFrame({"t": times[taken], "a": np.abs(m[taken])}).sort_values("t")
    keep_t, hist = {}, []
    for t, vals in d.groupby("t")["a"].apply(list).items():
        lo = t - pd.Timedelta(days=days)
        hist = [(ht, a) for ht, a in hist if ht >= lo]
        keep_t[t] = np.quantile([a for _, a in hist], q) if len(hist) >= 20 else np.nan
        hist.extend((t, a) for a in vals)
    thr = pd.Series(times).map(keep_t).to_numpy(dtype=float)
    return taken & np.isfinite(thr) & (np.abs(m) > thr)


def thin(side, keep, days, rng):
    """E's trades thinned at random to K's count within each day."""
    out = np.zeros_like(side)
    taken = np.flatnonzero(side != 0)
    for _, idx in pd.Series(taken).groupby(days[taken]):
        n = int(keep[idx.to_numpy()].sum())
        if n:
            pick = rng.choice(idx.to_numpy(), n, replace=False)
            out[pick] = side[pick]
    return out


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    rng = np.random.default_rng(0)
    day, plac = {}, {k: [[] for _ in range(DRAWS)] for k in HOLDS}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        per = [t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs]
        ts, days = j["time"].to_numpy(), j["time"].dt.floor("D").to_numpy()
        m = np.mean(per, axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        side = sides(m, ts, "split")
        keep = conviction(m, side, j["time"])
        k_side = np.where(keep, side, 0.0)
        top5 = j.loc[k_side != 0, "coin"].value_counts().head(5).index
        no5 = np.where(j["coin"].isin(top5).to_numpy(), 0.0, k_side)
        books = {"K": k_side, "K_no5": no5, "K_long": np.where(k_side > 0, k_side, 0.0),
                 "K_short": np.where(k_side < 0, k_side, 0.0)}
        for d_, q in ((15, 0.5), (60, 0.5), (30, 0.67)):
            books[f"K_{d_}d_q{q}"] = np.where(conviction(m, side, j["time"], d_, q), side, 0.0)
        for i, p in enumerate(per):
            sd = sides(p, ts, "split")
            books[f"K_seed{runs[i][1]}"] = np.where(conviction(p, sd, j["time"]), sd, 0.0)
        for k in HOLDS:
            fk = fwd(j, k)
            rk = centred(fk, ts)
            for name, sd in books.items():
                day.setdefault(f"{name}{k}", []).append(day_pnl(j, sd, s, rk, TAKER) * 5 / k)
            day.setdefault(f"K_abs{k}", []).append(day_pnl(j, k_side, s, fk, TAKER) * 5 / k)
            for dr in range(DRAWS):
                plac[k][dr].append(day_pnl(j, thin(side, keep, days, rng), s, rk, TAKER) * 5 / k)
        print(f"== {fold}: E {(side != 0).sum()} K {(k_side != 0).sum()} no5 {(no5 != 0).sum()} top5 {list(top5)}",
              flush=True)
    print("== pooled, taker 0.0016 (rule: >= 5/7 folds > 0, CI > 0)")
    for name in day:
        line(name, day[name])
    for k in HOLDS:
        kv = pd.concat(day[f"K{k}"]).mean()
        pv = np.array([pd.concat(plac[k][dr]).mean() for dr in range(DRAWS)])
        p95 = np.quantile(pv, 0.95)
        print(f"  placebo hold {k}: K {kv * 100:+.3f}% | thinned E mean {pv.mean() * 100:+.3f}% p95 "
              f"{p95 * 100:+.3f}% max {pv.max() * 100:+.3f}% | K above p95: {kv > p95}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
