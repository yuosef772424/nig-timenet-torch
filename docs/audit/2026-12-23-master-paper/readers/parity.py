"""Known answer of the paper runner: November 2026, already read in the exam, must come back (run 2026-12-23)."""
import json, shutil, sys; sys.path.insert(0, "lab/xs")
from pathlib import Path
import numpy as np, pandas as pd, xs_paper as P, xs_run as R, xs_book as B, xs_data as X
S = Path(sys.argv[1]); a, b = S / "paper", S / "paper_nov"
for d, col in (("raw4h", "t"), ("fund", "calc_time")):
    shutil.rmtree(b / d, ignore_errors=True); (b / d).mkdir(parents=True)
    for p in (a / d).glob("*.parquet"):
        f = pd.read_parquet(p); f = f[f[col].astype("int64") < pd.Timestamp("2026-12-01").value // 10**6]
        if len(f): f.to_parquet(b / d / p.name)
m, uni, names, x, _ = R.prepare(str(b), Path("/tmp"), holdout=True)
days = np.flatnonzero(uni.index >= "2026-10-28"); ranks = P.signal(m, uni, x, names, days)
z = np.load(S / "nov.npz"); idx = pd.to_datetime(z["days"]); print(uni.index[-1], idx[-1], "coins", uni.shape[1], len(z["coins"]))
ref = [pd.DataFrame(s, idx, z["coins"]) for s in z["s"]]
u = ref[0].notna(); v = uni.loc[idx].reindex(columns=z["coins"], fill_value=False)
print("tradable coins a day, exam and paper", u.sum(axis=1).mean(), v.sum(axis=1).mean(), "different cells", int((u != v).sum().sum()), "cells of coins missing here", [c for c in z["coins"][u.any().to_numpy()] if c not in uni.columns][:5])
rr = [r.rank(axis=1, pct=True) for r in ref]
print("largest rank difference by seed", [float((r.loc[idx].reindex(columns=z["coins"]) - q).abs().max().max()) for r, q in zip(ranks, rr)])
sig = sum(ranks[1:], ranks[0]) / 4; sealed = uni.columns.isin(json.loads(P.F.HOLDOUT.read_text())["sealed"])
n = B.pnl(B.weights(sig, m, uni & ~sealed), m)["net"].loc["2026-11-01":]; print("(b) November, exam -0.3 %:", round(n.sum() * 100, 3), len(n))
