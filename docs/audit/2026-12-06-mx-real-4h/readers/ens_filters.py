"""Round 17e (PREREGISTERED.md, "Round 17e"): consensus and conviction filters on the four-seed ensemble's split book,
judged at taker cost. Usage: ens_filters.py Y365_OUT Y365B_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import day_pnl, sides
from edge import fwd
from ens_books import line
from forest_merges import TAKER, centred
from read_r5 import load

HOLDS = (5, 10, 20)


def conviction(m, side, times):
    """Keep a trade when |m| is above the median |m| of the book's trades in the trailing 30 days (causal)."""
    taken = side != 0
    d = pd.DataFrame({"t": times[taken], "a": np.abs(m[taken])}).sort_values("t")
    by_t = d.groupby("t")["a"].apply(list)
    keep_t = {}
    hist = []                                     # (time, |m|) of earlier timestamps
    for t, vals in by_t.items():
        lo = t - pd.Timedelta(days=30)
        hist = [(ht, a) for ht, a in hist if ht >= lo]
        keep_t[t] = np.median([a for _, a in hist]) if len(hist) >= 20 else np.nan
        hist.extend((t, a) for a in vals)
    thr = pd.Series(times).map(keep_t).to_numpy(dtype=float)
    return taken & np.isfinite(thr) & (np.abs(m) > thr)


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    day, gross, count = {}, {}, {}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        per = [t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs]
        ts = j["time"].to_numpy()
        m = np.mean(per, axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        side = sides(m, ts, "split")
        votes = np.sum([sides(p, ts, "split") == side for p in per], axis=0)
        books = {"E": side, "C": np.where((side != 0) & (votes >= 3), side, 0.0),
                 "K": np.where(conviction(m, side, j["time"]), side, 0.0)}
        for k in HOLDS:
            rk = centred(fwd(j, k), ts)
            for name, sd in books.items():
                for c in (RT, TAKER):
                    day.setdefault(f"{name}{k}_{c}", []).append(day_pnl(j, sd, s, rk, c) * 5 / k)
                ok = (sd != 0) & np.isfinite(rk)
                gross.setdefault(f"{name}{k}", []).append(sd[ok] * rk[ok])
        for name, sd in books.items():
            count[name] = count.get(name, 0) + int((sd != 0).sum())
        print(f"== {fold}: " + " ".join(f"{n} {(sd != 0).sum()}" for n, sd in books.items()), flush=True)
    print("== pooled (E = ensemble split; C = >= 3 of 4 seeds agree; K = |margin| above its trailing 30-day median)")
    for k in day:
        line(k, day[k])
    for k, v in gross.items():
        g = np.concatenate(v)
        print(f"  gross/trade {k:4s} {g.mean() * 100:+.3f}% n {len(g)}")
    print("  trades: " + " ".join(f"{n} {c}" for n, c in count.items()))


if __name__ == "__main__":
    main(*sys.argv[1:3])
