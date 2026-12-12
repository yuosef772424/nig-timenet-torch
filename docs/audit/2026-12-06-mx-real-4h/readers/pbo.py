"""Round PBO (PREREGISTERED.md "Round PBO"): CSCV probability of backtest overfitting over the day files.
Columns are per-capital day series indexed by (fold, day), folds 0-6, built as dsr.py's ``pooled`` (the day sum).
Universe ALL: every kept `_net_` book; ARM: one column per kept file, its E5_rel_mark_net_0.0004 book.
Usage: pbo.py LOGS_DIR     (python pbo.py --selftest runs the synthetic checks)"""
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from dsr import dsr, effective_n, pooled, sharpe, sr0
from scipy import stats

ARM_KEY = "E5_rel_mark_net_0.0004"
LAST_FOLD = 6


def block_stats(m: np.ndarray, s: int):
    """Per block (contiguous, in row order): sums, sums of squares (blocks x N) and counts (blocks)."""
    parts = np.array_split(np.arange(len(m)), s)
    return (np.stack([m[p].sum(0) for p in parts]), np.stack([(m[p] ** 2).sum(0) for p in parts]),
            np.array([len(p) for p in parts], float))


def sr_of(x, bs, bq, bn):
    """SR / day (ddof 1) of the block unions given by the 0/1 rows of x (splits x blocks), per column."""
    n = (x @ bn)[:, None]
    mean = (x @ bs) / n
    var = ((x @ bq) - n * mean ** 2) / (n - 1)
    return mean / np.sqrt(np.where(var > 0, var, np.nan))


def cscv(m: np.ndarray, s: int = 16, chunk: int = 500, track: int | None = None):
    """All C(s, s/2) splits. Returns IS SR and OOS SR of n*, w of n*, and (optional) the OOS relative rank of column
    ``track``. Relative rank = (1-based ascending rank among N columns) / (N + 1)."""
    bs, bq, bn = block_stats(m, s)
    ts, tq, tn = bs.sum(0), bq.sum(0), bn.sum()
    combos = np.array(list(itertools.combinations(range(s), s // 2)))
    big = np.zeros((len(combos), s))
    big[np.arange(len(combos))[:, None], combos] = 1.0
    n_col = m.shape[1]
    is_sr, oos_sr, w, wt = [], [], [], []
    for a in range(0, len(big), chunk):
        x = big[a:a + chunk]
        sr_is = np.nan_to_num(sr_of(x, bs, bq, bn), nan=-np.inf)
        n_is = (x @ bn)[:, None]
        mean_o = (ts - x @ bs) / (tn - n_is)
        var_o = ((tq - x @ bq) - (tn - n_is) * mean_o ** 2) / (tn - n_is - 1)
        sr_oos = np.nan_to_num(mean_o / np.sqrt(np.where(var_o > 0, var_o, np.nan)), nan=0.0)
        star = sr_is.argmax(1)
        r = np.arange(len(x))
        is_sr.append(sr_is[r, star])
        oos_sr.append(sr_oos[r, star])
        w.append(((sr_oos < sr_oos[r, star][:, None]).sum(1) + 1) / (n_col + 1))
        if track is not None:
            wt.append(((sr_oos < sr_oos[:, [track]]).sum(1) + 1) / (n_col + 1))
    return np.concatenate(is_sr), np.concatenate(oos_sr), np.concatenate(w), (np.concatenate(wt) if wt else None)


def report(name: str, m: np.ndarray, s: int = 16, track: int | None = None):
    is_sr, oos_sr, w, wt = cscv(m, s, track=track)
    lam = np.log(w / (1 - w))
    pbo = float(np.mean(lam <= 0))
    verdict = "INFORMATIVE" if pbo < 0.25 else ("WEAK" if pbo < 0.5 else "NOISE")
    slope = float(np.polyfit(is_sr, oos_sr, 1)[0])
    print(f"  {name} S={s}: N {m.shape[1]} T {m.shape[0]} splits {len(w)} | PBO {pbo:.3f} {verdict} | "
          f"mean OOS SR/day of n* {oos_sr.mean():+.4f}, "
          f"share < 0 {np.mean(oos_sr < 0):.3f}, OOS-on-IS slope {slope:+.3f}, "
          f"median w {np.median(w):.3f}, mean IS SR {is_sr.mean():+.4f}", flush=True)
    return pbo, wt


def day_series(d: pd.DataFrame, key: str) -> pd.Series:
    g = d[(d["key"] == key) & (d["fold"] <= LAST_FOLD)]
    return g.groupby(["fold", "day"])["pnl"].sum()


def selftest() -> None:
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, (700, 40))
    p0, _ = report("noise", noise)
    drift = noise.copy()
    drift[:, 7] += 0.01
    p1, _ = report("drift", drift)
    assert 0.35 < p0 < 0.65 and p1 < 0.05, (p0, p1)
    print("selftest ok")


def main(logs: str) -> None:
    files = sorted(Path(logs).glob("*_days.parquet"))
    data = {f: pd.read_parquet(f) for f in files}
    cov = {}
    for f, d in data.items():
        nets = [k for k in d["key"].unique() if "_net_" in k]
        idx = d[d["key"].isin(nets) & (d["fold"] <= LAST_FOLD)].groupby(["fold", "day"]).size().index
        cov[f] = frozenset(idx)
    modal, cnt = max(Counter(cov.values()).items(), key=lambda kv: (kv[1], len(kv[0])))
    modal_idx = pd.MultiIndex.from_tuples(sorted(modal), names=["fold", "day"])
    print(f"== {len(files)} day files; modal (fold, day) set: {len(modal)} rows, shared by {cnt} files, "
          f"folds {sorted({a for a, _ in modal})}")
    cols, arm, kept = {}, {}, []
    for f, d in data.items():
        nets = [k for k in d["key"].unique() if "_net_" in k]
        if not modal <= cov[f]:
            print(f"  DROPPED {f.name}: keys {d['key'].nunique()} (net {len(nets)}), coverage {len(cov[f])} of "
                  f"{len(modal)} modal rows, folds {sorted({a for a, _ in cov[f]})}")
            continue
        nk = 0
        for k in nets:
            sr = day_series(d, k).reindex(modal_idx)
            if sr.isna().any():
                print(f"  dropped column {f.stem}:{k} ({int(sr.isna().sum())} modal rows missing)")
                continue
            cols[f"{f.stem}:{k}"] = sr.to_numpy()
            nk += 1
            if k == ARM_KEY:
                arm[f.stem] = sr.to_numpy()
        kept.append(f)
        print(f"  kept {f.name}: keys {d['key'].nunique()} (net {len(nets)}, kept {nk}), coverage {len(cov[f])} rows")
    print("== CSCV")
    report("ALL", np.column_stack(list(cols.values())))
    am = np.column_stack(list(arm.values()))
    q = [i for i, n in enumerate(arm) if "q0123" in n]
    print(f"  ARM files used ({len(arm)}); q0123 file: {[list(arm)[i] for i in q]}")
    for s in (16, 10, 20):
        _, wt = report("ARM", am, s, track=q[0] if q else None)
        if wt is not None:
            print(f"    median OOS relative rank of {list(arm)[q[0]]} E5 maker: {np.median(wt):.3f} "
                  f"(share of splits above 0.5: {np.mean(wt > 0.5):.3f})", flush=True)
    print("== DSR (V = SR variance over all books of the current day files, as dsr.py)")
    srs = np.array([sharpe(pooled(d, k)) for d in data.values() for k in d["key"].unique()])
    var = float(srs.var(ddof=1))
    print(f"  books {len(srs)} | SR/day mean {srs.mean():+.4f} sd {np.sqrt(var):.4f} | SR0 at N100 {sr0(var, 100):.4f} "
          f"N150 {sr0(var, 150):.4f}")
    nb, ent, pr = effective_n(files)
    print(f"  effective N of {nb} net books: eigen-entropy {ent:.1f}, participation ratio {pr:.1f}")
    for tag in ("q0123", "Y365x2"):
        hit = [f for f in files if tag.lower() in f.stem.lower()]
        print(f"  files for {tag}: {[f.name for f in hit]}")
        for f in hit:
            d = data[f]
            for key in (ARM_KEY, "K10_rel_mark_net_0.0016"):
                if key not in set(d["key"]):
                    continue
                v = pooled(d, key)
                print(f"   {f.stem} {key} T {len(v)} SR/day {sharpe(v):+.4f} skew {stats.skew(v):+.2f} kurt "
                      f"{stats.kurtosis(v, fisher=False):.1f} | DSR N100 {dsr(v, var, 100):.3f} "
                      f"N150 {dsr(v, var, 150):.3f}", flush=True)


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["--selftest"] else main(*sys.argv[1:])
