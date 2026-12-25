"""Round LOSS080, amendment 2, EARLIER: ``python -W ignore docs/audit/2026-12-25-loss080/readers/earlier.py ROOT prep|train SEED [ARM]|read RUNS [ARM]``
from the repository root. ROOT: a folder of its own with raw4h and fund (links do). The folds start at 2021-07-01 and end at 2022-06-30."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "lab/arch", "docs/audit/2026-12-25-bad-days/readers"]
import xs_run as R  # noqa: E402

QS = [str(q) for q in pd.period_range("2021Q3", "2022Q2", freq="Q")]
every = R.folds
R.folds = lambda index, start="2021-07-01": (f for f in every(index, start) if str(f[0]) in QS)


def read(root: str, runs: Path, arm: str = "manyabs") -> None:
    import bad_read as Q
    import xs_data as X
    m = X.load(root)
    uni = X.universe(m)
    move = 100 * (m["px"].shift(-5) / m["px"] - 1).where(uni)
    days = uni.loc["2021-07-01":"2022-06-30"].index
    z, mid = [], []
    for s in sorted(runs.glob(f"{arm}_s*")):
        a, c = pd.DataFrame(np.nan, uni.index, uni.columns), pd.Series(np.nan, uni.index)
        for q, _, _, te in R.folds(uni.index):
            g = np.load(s / str(q) / "e024.npz")
            a.iloc[np.flatnonzero(te)] = g["test"].astype(np.float64)
            c.iloc[np.flatnonzero(te)] = np.nanmean(np.nanmean(g["val"].astype(np.float64), axis=1))
        z.append(a.where(uni & move.notna()).loc[days])
        mid.append(c.loc[days])
    y = move.loc[days].mean(axis=1)
    f = sum(a.gt(c, axis=0).where(a.notna()).mean(axis=1) for a, c in zip(z, mid, strict=True)) / len(z)
    level, sig = sum(a.mean(axis=1) - c for a, c in zip(z, mid, strict=True)) / len(z), sum(a.rank(axis=1, pct=True) for a in z) / len(z)

    def book(up: pd.Series) -> pd.Series:
        n = np.round(sig.notna().sum(axis=1) * 0.2)
        kb = np.round(n * up).to_numpy()[:, None]
        buy = sig.rank(axis=1, ascending=False, method="first").to_numpy() <= kb
        sell = sig.rank(axis=1, method="first").to_numpy() <= n.to_numpy()[:, None] - kb
        return (move.loc[days].where(buy).fillna(0) - move.loc[days].where(sell).fillna(0)).sum(axis=1) / n - 0.16

    tilt, half = book(f), book(pd.Series(0.5, days))
    v = Q.boot_corr(level.to_numpy(), y.to_numpy(), 0.95)
    print(f"{len(days)} days, {sig.notna().sum(axis=1).mean():.0f} coins a day, seeds {len(z)}; the market's five days: mean {y.mean():+.2f} %, called up {100 * f.mean():.0f} % of the coins")
    print(f"forecast against the market: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]")
    t = pd.DataFrame({"TILT": tilt, "FIXED": half, "all buys": y - 0.16, "called up": 100 * f})
    print(t.groupby(days.to_period("Q")).mean().round(2).to_string())
    for k in ("TILT", "FIXED"):
        x = t[k]
        print(f"{k}: {x.mean():+.2f} % a trade, spread {x.std():.2f}, days lost {100 * (x < 0).mean():.0f} %, longest run {Q.in_runs(x)[1]}, worst run {Q.runs(x)['sum'].min():.0f}")
    print("EARLIER", "HOLDS" if v[0] > 0 and tilt.mean() > half.mean() else "DOES NOT HOLD")


if __name__ == "__main__":
    root, what, *rest = sys.argv[1:]
    arm = rest[1] if len(rest) > 1 else "manyabs"
    if what == "prep":
        import arch_prep
        sys.argv = ["", root]
        arch_prep.main()
    elif what == "train":
        import xs_more
        sys.argv = ["", root, str(Path(root) / "runs"), arm, rest[0], ",".join(QS), "--stop", "0", "--epochs", "24", "--every", "24", *(["--cosine"] if arm == "manyabs" else [])]
        xs_more.main()
    else:
        read(root, Path(rest[0]), arm)
