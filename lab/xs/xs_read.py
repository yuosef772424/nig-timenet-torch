"""XS1 reading of the arms that ran: audit checks, legs, deciles, entry delay.
``python lab/xs/xs_read.py ROOT OUT [--shuffle | --gpu FOLDER]``: with a folder, its arms beside the references."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_run as R  # noqa: E402

LAGS = (4, 8, 16, 28)                                              # hours after the decision: 0, 4, 12, 24 later


def deciles(sig: pd.DataFrame, y: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Mean and median 5-day return over the day's mean, by signal decile (per cent)."""
    s = sig.where(y.notna())
    q = np.ceil(s.rank(axis=1, pct=True) * n)
    ex = y.sub(y.where(s.notna()).mean(axis=1), axis=0)
    day = {k: ex.where(q == k) for k in range(1, n + 1)}
    return pd.DataFrame({"mean": {k: v.mean(axis=1).mean() * 100 for k, v in day.items()},
                         "median": {k: v.median(axis=1).mean() * 100 for k, v in day.items()}}).T


def gpu_arms(folder: Path, index: pd.DatetimeIndex, columns: pd.Index, name: str = "master") -> dict[str, pd.DataFrame]:
    """The finished GPU arms of ``folder``; a seed (folders ``<name>_s*``) counts only with all eight quarters."""
    arms = {}
    for p in sorted(folder.glob("K*.npz")):
        z = np.load(p)
        arms[p.stem] = pd.DataFrame(z["pct"], index, columns)
        arms[p.stem + "_published"] = pd.DataFrame(z["z"], index, columns)
    for d in sorted(folder.glob(f"{name}_s*")):
        parts = {pd.Period(p.stem, "Q"): np.load(p) for p in d.glob("*.npy")}
        if len(parts) == 8:
            s = np.full((len(index), len(columns)), np.nan)
            for q, v in parts.items():
                s[index.to_period("Q") == q] = v
            arms[d.name.upper()] = pd.DataFrame(s, index, columns)
    return arms


def shuffled(root: str, out: Path) -> None:
    m, uni, _, x, y = R.prepare(root, out)
    rng, z = np.random.default_rng(0), R.cs_z(y).copy()
    for row in z:
        k = np.flatnonzero(np.isfinite(row))
        row[k] = row[rng.permutation(k)]
    for name, s in (("RIDGE", R.ridge_signal(x, z, uni, y.index)), ("LGB_s0", R.lgb_signal(x, z, uni, y.index, 0))):
        ic = B.rank_ic(pd.DataFrame(s, y.index, y.columns), y).loc[slice(*R.JUDGED)].mean()
        print(f"SHUFFLE {name} rank IC {ic:.4f}", flush=True)


def main() -> None:
    root, out = sys.argv[1], Path(sys.argv[2])
    if "--shuffle" in sys.argv:
        return shuffled(root, out)
    sig = pd.read_pickle(out / "signals.pkl")
    ms = {}
    for lag in LAGS:
        X.LAG = pd.Timedelta(hours=lag)
        ms[lag] = X.load(root)
    m = ms[4]
    uni = X.universe(m)
    y = X.label(m, uni)
    sig["CARRY"] = R.rules(m)["CARRY"]
    if "--gpu" in sys.argv:
        sig |= gpu_arms(Path(sys.argv[sys.argv.index("--gpu") + 1]), y.index, y.columns)
        print("ALL ARMS\n" + pd.DataFrame({k: B.read(s, m, uni, y, *R.JUDGED) for k, s in sig.items()}).T.to_string())
    else:
        pd.to_pickle(sig, out / "signals.pkl")
    span = slice(*R.JUDGED)
    fmt = {"float_format": lambda v: f"{v:.3f}"}
    print("CARRY recomputed\n" + pd.DataFrame({"CARRY": B.read(sig["CARRY"], m, uni, y, *R.JUDGED)}).T.to_string(**fmt))
    qv = m["qv"].rolling(30, min_periods=25).median().where(uni)
    liquid = uni & qv.ge(qv.median(axis=1), axis=0)
    ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
    rows, quarters, late = {}, {}, {}
    for k, s in sig.items():
        w = B.weights(s, m, uni)
        p = B.pnl(w, m).loc[span]
        x = p["net"].sort_values()
        cut = int(len(x) * 0.05)
        coin = (w * ret - w * m["fund"]).loc[span].sum()
        rows[k] = {"net": x.mean() * 100, "cost 0.15 %": B.pnl(w, m, 0.0015).loc[span, "net"].mean() * 100,
                   "tail cut": x.iloc[cut:-cut].mean() * 100,
                   "liquid": B.pnl(B.weights(s, m, liquid), m).loc[span, "net"].mean() * 100,
                   "top coin / sum": coin.abs().max() / abs(coin.sum()), "top coin": coin.abs().idxmax(),
                   "long leg": (w.clip(lower=0) * ret).loc[span].sum(axis=1).mean() * 100,
                   "short leg": (w.clip(upper=0) * ret).loc[span].sum(axis=1).mean() * 100,
                   "exposure": w.abs().sum(axis=1).loc[span].mean()}
        quarters[k] = p["net"].groupby(p.index.to_period("Q")).sum() * 100
        late[k] = {f"+{g - 4} h": B.pnl(w, ms[g]).loc[span, "gross"].mean() * 100 for g in LAGS}
    print("\nAUDIT AND LEGS (% a day)\n" + pd.DataFrame(rows).T.to_string(**fmt))
    print("\nNET BY QUARTER (%)\n" + pd.DataFrame(quarters).T.to_string(**fmt))
    print("\nGROSS BY ENTRY DELAY (% a day)\n" + pd.DataFrame(late).T.to_string(**fmt))
    for k in [k for k in sig if k not in ("REV5", "MOM30", "CARRY")]:
        print(f"\n{k}: 5-day return over the basket by decile (%)\n"
              + deciles(sig[k].loc[span], y.loc[span]).to_string(**fmt))
    cut = pd.Timestamp("2025-06-30")                               # CAUSAL on the real candles
    late_m = {k: v.copy() for k, v in m.items()}
    for v in late_m.values():
        v.loc[v.index > cut] *= 1.37
    late_m["px"].loc[cut:] *= 0.5
    a, b, days = X.alpha158(m), X.alpha158(late_m), slice(cut - 60 * X.DAY, cut)
    same = all(a[k].loc[days].equals(b[k].loc[days]) for k in a) and uni.loc[days].equals(X.universe(late_m).loc[days])
    print("\nCAUSAL: features and universe unchanged by later candles:", same)


if __name__ == "__main__":
    main()
