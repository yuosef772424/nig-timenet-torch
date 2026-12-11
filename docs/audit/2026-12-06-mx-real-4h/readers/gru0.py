"""Round GRU0 (PREREGISTERED.md "Round GRU0"): the GRU trunk against the transformer (e8) on fold 0.
Per seed: the test rank IC of the margin against the centred 5-bar move, and the E5 maker book's day mean (split
book: top 2.5 % long + bottom 2.5 % short of the margin, relative move, cost RT, model sizing). Per group: the seed
sd of both, and the 8-seed ensemble E5 (mean margin) with its day mean, SR / day and 90 % bootstrap CI.
Usage: gru0.py REF_DIR ARM_DIR   (each a folder of fold_000_seed_* folders; the first is the reference)
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import boot_ci, margin, rank_ic
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds


def read_fold(runs, fold):
    """Per seed (rank IC, E5 day mean, E5 SR) and the ensemble's (mean margin) E5 day P&L of one fold."""
    key = ["time", "coin"]
    tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
    rows = []
    for (_, s), j in zip(runs, tabs, strict=True):
        ts = j["time"].to_numpy()
        rel = centred(fwd(j, 5), ts)
        m, sc = margin(j), np.exp(j["y_close_difficulty"].to_numpy())
        d = day_pnl(j, sides(m, ts, "split"), sc, rel)
        rows.append({"fold": fold, "seed": s, "rank_ic": rank_ic(j, m, rel), "e5_day": d.mean(),
                     "e5_sr": d.mean() / d.std()})
    j = tabs[0]
    idx = pd.MultiIndex.from_frame(j[key])
    m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
    sc = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
    ts = j["time"].to_numpy()
    rel = centred(fwd(j, 5), ts)
    return pd.DataFrame(rows), day_pnl(j, sides(m, ts, "split"), sc, rel), rank_ic(j, m, rel)


def read(out):
    runs, folds = runs_and_folds(out)
    assert folds and folds[0] == "fold_000", f"{out}: no finished fold_000"
    per, days, ic = read_fold(runs, "fold_000")
    d = days.to_numpy()
    return per, {"n": len(runs), "day": d.mean(), "sr": d.mean() / d.std(), "ci": boot_ci(d), "ic": ic}


def main(ref, arm):
    out = {}
    for name, o in (("ref", ref), ("arm", arm)):
        per, ens = read(o)
        out[name] = (per, ens)
        print(f"== {name} {o}")
        print(per.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        print(f"seed sd: rank_ic {per.rank_ic.std():.5f}  e5_day {per.e5_day.std():.6f}  "
              f"mean: rank_ic {per.rank_ic.mean():.5f}  e5_day {per.e5_day.mean():.6f}")
        print(f"ensemble({ens['n']}): e5 day {ens['day']:.6f}  SR/day {ens['sr']:.4f}  "
              f"CI90 [{ens['ci'][0]:.6f}, {ens['ci'][1]:.6f}]  rank_ic {ens['ic']:.5f}")
    (pr, er), (pa, ea) = out["ref"], out["arm"]
    r_ic = pa.rank_ic.std() / pr.rank_ic.std()
    r_e5 = pa.e5_day.std() / pr.e5_day.std()
    stable = r_ic <= 0.7 and r_e5 <= 0.7
    not_worse = ea["sr"] >= er["sr"] - 0.010
    print(f"VERDICT sd ratio arm/ref: rank_ic {r_ic:.2f}  e5_day {r_e5:.2f}  -> more stable: {stable}; "
          f"ensemble SR arm {ea['sr']:.4f} vs ref {er['sr']:.4f} -> not worse: {not_worse}; "
          f"full 7-fold arm next: {stable and not_worse}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
