"""Round HLB (PREREGISTERED.md "Round HLB"): is the range head's ranking worth more than a trailing range?
R_hat = |pred_high| + |pred_low| (seed mean), R = |fut_high| + |fut_low|, B1 = R of the same coin 5 bars earlier,
B2 = the coin's mean R over rows whose hold ended before t (time + 20 h <= t) in the trailing 30 days (>= 30 rows).
B1 / B2 are built inside each fold's test frame. A NAME with "printed" is not judged (fold 7).
Usage: hlb.py NAME FOLDS OUT [OUT ...]   (FOLDS: "all" or a comma list such as fold_000,fold_001)"""
import sys

import numpy as np
import pandas as pd
from runs import runs_and_folds

KEY = ["time", "coin"]
STEP = pd.Timedelta(hours=4)


def frame(d):
    f = pd.read_parquet(f"{d}/panel_frame_test.parquet").reset_index(drop=True)
    f["time"] = pd.to_datetime(f["time"]).dt.tz_localize(None)
    return f.set_index(KEY)


def baselines(j):
    """B1, B2 per row of j (columns time, coin, R)."""
    s = j.set_index(KEY)["R"]
    prev = pd.MultiIndex.from_arrays([j["time"] - 5 * STEP, j["coin"]])
    b1 = s.reindex(prev).to_numpy()
    b2 = np.full(len(j), np.nan)
    for _, g in j.groupby("coin"):
        g = g.sort_values("time")
        t = g["time"].to_numpy()
        c = np.concatenate([[0.0], np.cumsum(g["R"].to_numpy())])
        lo = np.searchsorted(t, (g["time"] - pd.Timedelta(days=30)).to_numpy(), side="right")
        hi = np.searchsorted(t, (g["time"] - 5 * STEP).to_numpy(), side="right")
        n = hi - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            b2[j.index.get_indexer(g.index)] = np.where(n >= 30, (c[hi] - c[lo]) / n, np.nan)
    return b1, b2


def cs_rank_corr(d, cols):
    """Per-timestamp Spearman correlation matrix entries: dict (a, b) -> Series indexed by time (>= 5 coins)."""
    r = d.groupby("time")[cols].rank()
    r = r - r.groupby(d["time"]).transform("mean")
    n = d.groupby("time").size()
    out = {}
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            num = (r[a] * r[b]).groupby(d["time"]).sum()
            den = np.sqrt((r[a] ** 2).groupby(d["time"]).sum() * (r[b] ** 2).groupby(d["time"]).sum())
            out[(a, b)] = (num / den)[n >= 5]
    return out


def tline(label, x):
    x = x.dropna()
    t = x.mean() / x.std() * np.sqrt(len(x) / 5)
    print(f"  {label:<22s} mean IC {x.mean():+.4f}  t {t:+.2f}  timestamps {len(x)}", flush=True)
    return x.mean()


def main(name, folds_arg, *outs):
    runs, folds = runs_and_folds(*outs)
    if folds_arg != "all":
        folds = [f for f in folds if f in folds_arg.split(",")]
    parts = []
    for fold in folds:
        fr = [frame(f"{o}/{fold}_seed_{x}") for o, x in runs]
        idx = fr[0].index
        j = fr[0][["fut_high", "fut_low"]].copy()
        for c in ("pred_high", "pred_low"):
            j[c] = np.mean([f[c].reindex(idx).to_numpy(float) for f in fr], axis=0)
        j = j.reset_index()
        j["R_hat"] = j["pred_high"].abs() + j["pred_low"].abs()
        j["R"] = j["fut_high"].abs() + j["fut_low"].abs()
        j["B1"], j["B2"] = baselines(j)
        j["fold"] = fold
        parts.append(j)
        print(f"== {fold}: seeds {len(runs)}, rows {len(j)}, timestamps {j['time'].nunique()}, coins "
              f"{j['coin'].nunique()}, NaN share R_hat {j['R_hat'].isna().mean():.3f} R {j['R'].isna().mean():.3f} "
              f"B1 {j['B1'].isna().mean():.3f} B2 {j['B2'].isna().mean():.3f}", flush=True)
    d = pd.concat(parts, ignore_index=True)
    print(f"== {name}: {len(runs)} seeds, folds {folds}", flush=True)
    print(f"  signs: pred_high<0 {np.mean(d['pred_high'] < 0):.3f}  pred_low<0 {np.mean(d['pred_low'] < 0):.3f}  "
          f"fut_high<0 {np.mean(d['fut_high'] < 0):.3f}  fut_low<0 {np.mean(d['fut_low'] < 0):.3f}  "
          f"(means: pred_high {d['pred_high'].mean():+.5f} pred_low {d['pred_low'].mean():+.5f} "
          f"fut_high {d['fut_high'].mean():+.5f} fut_low {d['fut_low'].mean():+.5f})", flush=True)
    v = d.dropna(subset=["R_hat", "R", "B1", "B2"]).reset_index(drop=True)
    print(f"  rows with all of R_hat, R, B1, B2: {len(v)} of {len(d)}", flush=True)
    cols = ["R", "R_hat", "B1", "B2"]
    rc = cs_rank_corr(v, cols)
    print("1. per-timestamp cross-sectional rank IC with R (t = mean / std * sqrt(n_timestamps / 5))", flush=True)
    ic = {k: tline(k, rc[("R", k)]) for k in ("R_hat", "B1", "B2")}
    best = "B1" if ic["B1"] >= ic["B2"] else "B2"
    z = rc[("R", best)], rc[("R_hat", best)], rc[("R", "R_hat")]
    part = ((z[2] - z[0] * z[1]) / np.sqrt((1 - z[0] ** 2) * (1 - z[1] ** 2)))
    print(f"2. partial rank IC of R_hat with R given {best} (the better baseline by IC)", flush=True)
    pic = tline("partial", part)
    print("3. time-series rank IC per coin: R_hat / B2 with R / B2 (mean over coins)", flush=True)
    ts = []
    for _, g in v.groupby("coin"):
        if len(g) > 30:
            ts.append(g["R_hat"].div(g["B2"]).corr(g["R"].div(g["B2"]), method="spearman"))
    print(f"  mean over {len(ts)} coins {np.nanmean(ts):+.4f}  (min {np.nanmin(ts):+.3f}, max {np.nanmax(ts):+.3f})",
          flush=True)
    print("4. calibration, deciles of R_hat (pooled over the folds read)", flush=True)
    c = d.dropna(subset=["R_hat", "R"])
    dec = pd.qcut(c["R_hat"], 10, labels=False, duplicates="drop")
    tab = c.groupby(dec).agg(R_hat=("R_hat", "mean"), R=("R", "mean"), n=("R", "size"))
    for k, r in tab.iterrows():
        print(f"  d{k + 1:<2d} n {int(r['n']):6d}  mean R_hat {r['R_hat']:.5f}  mean R {r['R']:.5f}  "
              f"R / R_hat {r['R'] / r['R_hat']:.3f}", flush=True)
    print(f"  overall R / R_hat {c['R'].mean() / c['R_hat'].mean():.3f}", flush=True)
    h = d.dropna(subset=["pred_high", "fut_high"])
    lo = d.dropna(subset=["pred_low", "fut_low"])
    print(f"  fut_high / pred_high {h['fut_high'].mean() / h['pred_high'].mean():.3f}   "
          f"|fut_low| / |pred_low| {lo['fut_low'].abs().mean() / lo['pred_low'].abs().mean():.3f}", flush=True)
    print("5. verdict", flush=True)
    if "printed" in name:
        print("  printed only", flush=True)
        return
    top = max(ic["B1"], ic["B2"])
    if ic["R_hat"] >= top + 0.03 and pic >= 0.03:
        out = "MODEL ADDS"
    elif top >= ic["R_hat"] + 0.03:
        out = "BASELINE BETTER"
    else:
        out = "SAME"
    print(f"  {out}  (IC R_hat {ic['R_hat']:+.4f}, max baseline {top:+.4f}, partial {pic:+.4f})", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
