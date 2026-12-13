"""Round AGEDECAY (PREREGISTERED.md): does E5 know the market only for a while after its newest training day?
Folds 0-6 of the WD draw (rows and books as factattr.py): every test row gets m = floor((time - the fold's first test
time) / 30 days) + 1, clipped to 1..6. Per m, pooled over folds: E5 maker day mean and SR / day, folds with a positive
mean, mean per-timestamp rank IC of the margin against rk (diag_regime's ``one``). Slope of the fold-month IC on m with
fold fixed effects and a fold-cluster bootstrap (2000, seed 0). Printed only: fold 7 and the sealed rows by month after
their own train end, and the validation window / cut_v of the run folders.
Usage: agedecay.py WD_OUT FOLD7_OUT SEALED_ROWS"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from books_r11 import margin
from edge import fwd
from factattr import KEY, K, books_of, source_sealed
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

STEP = pd.Timedelta(days=30)
VAL_SHARE = 0.15


def month_of(t, start, clip=6):
    """m = floor((t - start) / 30 days) + 1, clipped to 1..clip (clip None: only the lower bound)."""
    m = np.floor((pd.DatetimeIndex(t) - start) / STEP).astype(int) + 1
    return np.clip(m, 1, clip) if clip else np.maximum(m, 1)


def fe_slope(ic, m, fold):
    """OLS slope of ic on m after demeaning both within each fold (fold fixed effects)."""
    d = pd.DataFrame({"ic": ic, "m": np.asarray(m, float), "f": fold})
    x = d["m"] - d.groupby("f")["m"].transform("mean")
    y = d["ic"] - d.groupby("f")["ic"].transform("mean")
    return float((x * y).sum() / (x * x).sum())


def boot_slope(ic, m, fold, n=2000, seed=0):
    """CI90 of the FE slope by resampling whole folds with replacement."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"ic": ic, "m": np.asarray(m, float), "f": fold})
    groups = {f: g for f, g in d.groupby("f")}
    keys = list(groups)
    out = []
    for _ in range(n):
        pick = rng.choice(len(keys), len(keys))
        s = pd.concat([groups[keys[i]].assign(f=c) for c, i in enumerate(pick)])
        out.append(fe_slope(s["ic"], s["m"], s["f"]))
    return float(np.percentile(out, 5)), float(np.percentile(out, 95))


def ic_series(time, mar, rk):
    """Per-timestamp Spearman IC as diag_regime's ``one`` (rank of both, NaN pairs dropped, > 5 finite rk)."""
    df = pd.DataFrame({"time": np.asarray(time), "mar": np.asarray(mar, float), "rk": np.asarray(rk, float)})

    def one(g):
        return g["mar"].rank().corr(g["rk"].rank()) if g["rk"].notna().sum() > 5 else np.nan
    return df.groupby("time").apply(one)


def fold_frames(out):
    runs, folds = runs_and_folds(out)
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(KEY)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        rk = centred(fwd(j, K), j["time"].to_numpy())
        yield fold, j["time"], m, rk, books_of(j, m, s)["E5"]


def by_month(label, rows, start, clip=None):
    """rows: [(fold, time, margin, rk, E5 day series)]. Prints per-m E5 and IC; returns the fold-month IC frame."""
    recs = []
    for fold, time, mar, rk, e5 in rows:
        ic = ic_series(time, mar, rk)
        st = start[fold] if isinstance(start, dict) else start
        recs.append(pd.DataFrame({"fold": fold, "m": month_of(ic.index, st, clip), "ic": ic.to_numpy(),
                                  "kind": "ic"}))
        recs.append(pd.DataFrame({"fold": fold, "m": month_of(e5.index, st, clip), "ic": e5.to_numpy(),
                                  "kind": "pnl"}))
    d = pd.concat(recs)
    print(f"== {label}: per month m (pooled)")
    for m in sorted(d["m"].unique()):
        p = d[(d["kind"] == "pnl") & (d["m"] == m)]
        i = d[(d["kind"] == "ic") & (d["m"] == m)]
        pos = (p.groupby("fold")["ic"].mean() > 0).sum()
        print(f"  m={m} days {len(p):4d} E5 day mean {p['ic'].mean() * 100:+.4f}% "
              f"SR/day {p['ic'].mean() / p['ic'].std():+.4f} folds>0 {pos}/{p['fold'].nunique()} | "
              f"timestamps {len(i):5d} mean rank IC {i['ic'].mean():+.4f}", flush=True)
    return d[d["kind"] == "ic"].groupby(["fold", "m"])["ic"].mean().reset_index()


def val_window(out, fold_dir_glob, label):
    """The validation window of a run folder: first / last validation row, the fold's train_end and the cut_v
    computed as train_end - val_share x train_span (train_span from the manifest; val_share the default 0.15)."""
    d = sorted(glob.glob(f"{out}/{fold_dir_glob}"))
    if not d:
        print(f"  {label}: no run folder {out}/{fold_dir_glob}")
        return
    d = d[0]
    v = pd.to_datetime(pd.read_parquet(f"{d}/panel_frame_val.parquet", columns=["time"])["time"])
    te = pd.Timestamp(json.load(open(f"{d}/fold_row.json"))["train_end"])
    man = Path(out) / "manifest.json"
    mm = re.search(r'"train_span":\s*"([^"]+)"', man.read_text()) if man.exists() else None
    span = mm.group(1) if mm else None
    cut = te - pd.Timedelta(span) * VAL_SHARE if span else None
    print(f"  {label}: val rows {v.min()} .. {v.max()} (read from {Path(d).name}/panel_frame_val.parquet); "
          f"train_end {te}; train_span {span} ({'manifest.json' if span else 'not found'});"
          f" cut_v computed = train_end - {VAL_SHARE} x "
          f"train_span = {cut}", flush=True)


def main(wd_out, f7_out, sealed):
    rows = [(f, *r) for f, *r in fold_frames(wd_out)]
    start = {f: t.min() for f, t, *_ in rows}
    print(f"== folds 0-6: first test times {[str(v.date()) for v in start.values()]}")
    tab = by_month("folds 0-6", rows, start, clip=6)
    print("  fold-month mean rank IC (rows fold, columns m=1..6):")
    wide = tab.pivot(index="fold", columns="m", values="ic")
    for f, r in wide.iterrows():
        print(f"   {f} " + " ".join(f"{v:+.4f}" for v in r))
    fold_i = tab["fold"].astype("category").cat.codes
    sl = fe_slope(tab["ic"], tab["m"], fold_i)
    lo, hi = boot_slope(tab["ic"], tab["m"], fold_i)
    early = wide[1]
    late = wide[[c for c in wide.columns if c >= 4]].mean(1)
    n_early = int((early > late).sum())
    print(f"  fold-month points {len(tab)}; FE slope of IC on m {sl:+.5f} per month, fold-cluster bootstrap CI90 "
          f"[{lo:+.5f}, {hi:+.5f}] (2000, seed 0)")
    print(f"  folds where m=1 IC > mean IC of m=4..6: {n_early}/{len(wide)}")
    print(f"  verdict: {'AGES' if hi < 0 and n_early >= 5 else 'FLAT'}")
    print("== newest trained day (validation cut) of the run folders")
    d_root = Path(sealed).resolve().parent.parent
    prod_out = d_root / "modular-rolling-y365prod-001" / "out"
    val_window(wd_out, "fold_000_seed_0", "WD fold 0")
    val_window(wd_out, "fold_006_seed_0", "WD fold 6")
    val_window(f7_out, "fold_007_seed_0", "fold 7")
    val_window(str(prod_out), "fold_000_seed_0", "prod")
    f7 = [(f, *r) for f, *r in fold_frames(f7_out)]
    te7 = pd.Timestamp(json.load(open(f"{f7_out}/fold_007_seed_0/fold_row.json"))["train_end"])
    by_month(f"fold 7 (printed only; m counted from its train_end {te7})", f7, te7)
    te_p = pd.Timestamp(json.load(open(f"{prod_out}/fold_000_seed_0/fold_row.json"))["train_end"])
    s = pd.read_parquet(sealed)
    s["time"] = pd.to_datetime(s["time"])
    rk = centred(s["fwd"].to_numpy(float), s["time"].to_numpy())
    by_month(f"sealed (printed only; m counted from the prod train_end {te_p})",
             [("sealed", s["time"], s["margin"], rk, source_sealed(sealed)["E5"])], te_p)


if __name__ == "__main__":
    main(*sys.argv[1:4])
