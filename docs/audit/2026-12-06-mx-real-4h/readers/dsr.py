"""Round P0-1 (PREREGISTERED.md, "Round P0-1"): the Deflated Sharpe Ratio of E5 maker against the number of trials.
Usage: dsr.py LOGS_DIR TAG [TAG ...]   (TAG reads LOGS_DIR/<TAG>_days.parquet)
SR is per day on the pooled day series of all folds (the scale per capital does not change it)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GAMMA = 0.5772156649
NS = (10, 30, 100, 300, 1000)
REF_N = 100


def pooled(d: pd.DataFrame, key: str) -> np.ndarray:
    g = d[d["key"] == key]
    return np.concatenate([x.groupby("day")["pnl"].sum().to_numpy() for _, x in g.groupby("fold")])


def sharpe(v: np.ndarray) -> float:
    s = v.std(ddof=1)
    return float(v.mean() / s) if s > 0 else 0.0


def sr0(var: float, n: int) -> float:
    z = stats.norm.ppf
    return float(np.sqrt(var) * ((1 - GAMMA) * z(1 - 1 / n) + GAMMA * z(1 - 1 / (n * np.e))))


def dsr(v: np.ndarray, var: float, n: int) -> float:
    sr, t = sharpe(v), len(v)
    g3, g4 = stats.skew(v), stats.kurtosis(v, fisher=False)
    den = np.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(stats.norm.cdf((sr - sr0(var, n)) * np.sqrt(t - 1) / den))


def effective_n(files) -> tuple[int, float, float]:
    """The effective number of independent net books: exp(entropy) of the correlation matrix's eigenvalues, and the
    participation ratio (sum l)^2 / sum l^2 (the Manus report, 2026-12-11). Both are printed; neither is chosen."""
    cols = {}
    for f in files:
        d = pd.read_parquet(f)
        for k in d["key"].unique():
            if "_net_" in k:
                g = d[d["key"] == k].groupby(["day", "fold"])["pnl"].sum().reset_index().drop_duplicates("day")
                cols[f"{f.stem}:{k}"] = g.set_index("day")["pnl"]
    c = pd.DataFrame(cols).corr(min_periods=200).fillna(0.0).to_numpy().copy()
    np.fill_diagonal(c, 1.0)
    lam = np.clip(np.linalg.eigvalsh(c), 0.0, None)
    q = lam[lam > 0] / lam.sum()
    return len(c), float(np.exp(-(q * np.log(q)).sum())), float(lam.sum() ** 2 / (lam ** 2).sum())


def main(logs: str, *tags: str) -> None:
    files = sorted(Path(logs).glob("*_days.parquet"))
    srs = []
    for f in files:
        d = pd.read_parquet(f)
        srs += [sharpe(pooled(d, k)) for k in d["key"].unique()]
    srs = np.array(srs)
    var = float(srs.var(ddof=1))
    print(f"== trials for V: {len(files)} day files, {len(srs)} books | SR/day mean {srs.mean():+.4f} "
          f"sd {np.sqrt(var):.4f} max {srs.max():+.4f}")
    print("   SR0 (per day) at N " + " ".join(f"{n}:{sr0(var, n):.4f}" for n in NS))
    nb, ent, pr = effective_n(files)
    print(f"   effective N of {nb} net books: eigen-entropy {ent:.1f}, participation ratio {pr:.1f}")
    for tag in tags:
        d = pd.read_parquet(Path(logs) / f"{tag}_days.parquet")
        for key in ("E5_rel_mark_net_0.0004", "K10_rel_mark_net_0.0016"):
            v = pooled(d, key)
            sr = sharpe(v)
            line = " ".join(f"N{n} {dsr(v, var, n):.3f}" for n in NS)
            verdict = "" if not key.startswith("E5") else (" SURVIVES" if dsr(v, var, REF_N) >= 0.95 else " FAILS")
            print(f"  {tag:12s} {key.split('_mark')[0] + (' maker' if '0004' in key else ' taker'):11s} T {len(v)} "
                  f"SR/day {sr:+.4f} (yr {sr * np.sqrt(365):+.2f}) skew {stats.skew(v):+.2f} "
                  f"kurt {stats.kurtosis(v, fisher=False):.1f} | DSR {line}{verdict}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
