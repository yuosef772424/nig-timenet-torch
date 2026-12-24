"""After the registered reading (information): what storing float16 costs, and the rank IC by age with its CI.
``python after.py ROOT AGE_SCORES SCORES.npz`` (SCORES.npz as in whenfails.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-24-when-fails/readers"]
import whenfails as W  # noqa: E402

B, X, FOUR = W.B, W.X, W.SPANS["four years"]
m = X.load(sys.argv[1])
uni, src = X.universe(m), Path(sys.argv[2])
sig = W.load_scores(sys.argv[3], uni)[0]["MASTER"]
for t in (np.float64, np.float16):
    s = pd.DataFrame(sig.to_numpy().astype(t).astype(float), sig.index, sig.columns)
    print(t.__name__, "recorded scores, net", round(B.pnl(B.weights(s, m, uni), m)["net"].loc[FOUR].mean() * 100, 4))
y, days = X.label(m, uni), pd.read_csv(src / "days.csv", index_col=0, parse_dates=True).index
coins, q = pd.read_csv(src / "coins.csv", index_col=0).iloc[:, 0], uni.index.to_period("Q")
ic = {}
for p in sorted(src.glob("*.npy")):
    v = pd.Period(p.stem, "Q")
    s = pd.DataFrame(np.load(p).astype(float), days, coins).reindex(uni.index, columns=uni.columns)
    a = B.rank_ic(s.where(uni), y)
    ic[v] = a.where(pd.Series([t.ordinal - v.ordinal >= 4 for t in q], a.index))
old, new = pd.DataFrame(ic).mean(axis=1).loc[FOUR].dropna(), B.rank_ic(sig.where(uni), y)
d = (old - new.loc[old.index]).to_numpy()
i = W.boot(d, 10, 4000)
print(f"rank IC, 4 quarters or older less fresh: {d.mean():+.4f} CI95", np.round(np.quantile(d[i].mean(1), [0.025, 0.975]), 4))
