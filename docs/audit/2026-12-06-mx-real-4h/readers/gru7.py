"""Round GRU0, owner amendment (PREREGISTERED.md "Round GRU0", amendment 15:50): the GRU trunk against the transformer
on the SAME seeds (0 / 1) and the same 7 folds (Y365, `modular-rolling-y365-001`). Per fold and seed: rank IC and the
E5 maker split book's day mean (as gru0.py); per fold: the 2-seed ensemble's E5 day mean and the seed gap
|seed 0 - seed 1|; pooled over the folds: the ensemble's E5 day mean, SR / day, 90 % CI, folds > 0, the fold sd.
Usage: gru7.py REF_OUT ARM_OUT   (any arm against a reference on the same seeds and folds; Round ENC uses it too)
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import boot_ci
from gru0 import read_fold
from runs import runs_and_folds


def read(out):
    runs, folds = runs_and_folds(out)
    per, days, ics = [], [], []
    for f in folds:
        p, d, ic = read_fold(runs, f)
        per.append(p)
        days.append(d.rename(f))
        ics.append(ic)
    return folds, pd.concat(per), days, ics


def gap(per, col):
    return per.groupby("fold")[col].agg(lambda v: v.max() - v.min())


def main(ref, arm):
    res = {}
    for name, o in (("ref", ref), ("arm", arm)):
        res[name] = read(o)
    common = sorted(set(res["ref"][0]) & set(res["arm"][0]))
    print(f"folds read by both: {len(common)} {common}")
    summ = {}
    for name in ("ref", "arm"):
        folds, per, days, ics = res[name]
        keep = [i for i, f in enumerate(folds) if f in common]
        per = per[per.fold.isin(common)]
        fold_day = pd.Series([days[i].mean() for i in keep], index=common)
        pooled = np.concatenate([days[i].to_numpy() for i in keep])
        g_ic, g_e5 = gap(per, "rank_ic"), gap(per, "e5_day")
        summ[name] = {"sr": pooled.mean() / pooled.std(), "pos": int((fold_day > 0).sum()), "fold_sd": fold_day.std(),
                      "gap_ic": g_ic.mean(), "gap_e5": g_e5.mean(), "worst": fold_day.min()}
        print(f"== {name} {ref if name == 'ref' else arm}")
        print(per.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        tab = pd.DataFrame({"ens_e5_day": fold_day, "ens_rank_ic": [ics[i] for i in keep], "seed_gap_ic": g_ic,
                            "seed_gap_e5": g_e5})
        print(tab.to_string(float_format=lambda v: f"{v:.5f}"))
        ci = boot_ci(pooled)
        s = summ[name]
        print(f"pooled ensemble E5: day {pooled.mean():.6f}  SR/day {s['sr']:.4f}  CI90 [{ci[0]:.6f}, {ci[1]:.6f}]  "
              f"folds > 0: {s['pos']}/{len(common)}  fold sd {s['fold_sd']:.6f}  worst fold {s['worst']:.6f}  "
              f"mean seed gap: rank_ic {s['gap_ic']:.5f}  e5_day {s['gap_e5']:.6f}")
    r, a = summ["ref"], summ["arm"]
    seeds = a["gap_ic"] <= 0.7 * r["gap_ic"] and a["gap_e5"] <= 0.7 * r["gap_e5"]
    folds = a["fold_sd"] <= 0.7 * r["fold_sd"] and a["pos"] >= r["pos"]
    not_worse = a["sr"] >= r["sr"] - 0.010
    print(f"VERDICT seed-stable (gaps <= 0.7 x ref): {seeds}; fold-stable (fold sd <= 0.7 x ref and folds > 0 >= "
          f"ref's): {folds}; not worse (SR >= ref - 0.010): {not_worse} (arm {a['sr']:.4f}, ref {r['sr']:.4f})")


if __name__ == "__main__":
    main(*sys.argv[1:3])
