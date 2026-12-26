"""Round LOSS080, part D, written AFTER ``panel_tilt.txt`` was seen (information, chooses nothing): is the view real, can it be traded, does its strength
lift it over the cost? ``python -W ignore .../panel_tilt_check.py SLIM.parquet``"""
import contextlib
import io
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "docs/audit/2026-12-25-loss080/readers")
with contextlib.redirect_stdout(io.StringIO()):
    import panel_tilt as P  # noqa: E402

y, mu, mid = P.y, P.mu, P.mid
up = sum(m.gt(mid[s], axis=0).where(m.notna()).mean(axis=1) for s, m in mu.items()) / 2
level, sig = sum(m.mean(axis=1) - mid[s] for s, m in mu.items()) / 2, sum(m.rank(axis=1, pct=True) for m in mu.values()) / 2
half = pd.Series(0.5, y.index)
grid = y.reindex(pd.date_range(y.index[0], y.index[-1], freq="4h"))
print("1. entry later (the forecast is known at the close it is priced at)")
for k in (0, 1, 2, 3, 6):
    g = grid.shift(-k).reindex(y.index)
    m = g.mean(axis=1)
    j = m.notna()
    v = P.Q.boot_corr(level[j].to_numpy(), m[j].to_numpy(), 0.95, 60, 1000)
    print(f"  {4 * k:2d} h later: market {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]; before cost TILT {P.book(sig, up, g).mean() + P.COST:+.3f}, FIXED {P.book(sig, half, g).mean() + P.COST:+.3f} % a trade")
print("2. is it only the last move turning back? rank correlation, the market's own last moves taken out")
w = grid.mean(axis=1)
past = pd.DataFrame({f"{8 * k} h": sum(w.shift(2 * i) for i in range(1, k + 1)) for k in (1, 3, 9)}).reindex(y.index)
m = pd.concat([level, y.mean(axis=1), past], axis=1).dropna().rank()
c = np.linalg.pinv(np.corrcoef(m.to_numpy().T))
print(f"  bare {m.iloc[:, 0].corr(m.iloc[:, 1]):+.3f}, taken out {-c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]):+.3f}; the view with the last 8, 24, 72 h:", *(f"{m.iloc[:, 0].corr(m.iloc[:, i]):+.2f}" for i in (2, 3, 4)),
      "| the last 8, 24, 72 h with the next 8 h:", *(f"{m.iloc[:, 1].corr(m.iloc[:, i]):+.3f}" for i in (2, 3, 4)))
print("3. by the strength of the view, ranked among the 1000 moments before it")
r = level.abs().rolling(1000, min_periods=300).rank(pct=True)
s = level.rolling(1000, min_periods=300).rank(pct=True)
x, z = P.book(sig, up, y), P.book(sig, half, y)
b = pd.cut(r, [0, .5, .8, .9, .95, 1], labels=["weak half", "50-80", "80-90", "90-95", "strongest 5 %"])
rows = {}
for k, i in x.groupby(b, observed=True).groups.items():
    q = x[i]
    rows[k] = {"moments": len(i), "TILT net": q.mean(), **{h: q[q.index.isin(x.loc[v].index)].mean() for h, v in P.HALVES.items()}, "FIXED net": z[i].mean(), "folds > 0": int((q.groupby(P.fold[i]).mean() > 0).sum())}
print(pd.DataFrame(rows).T.round(3).to_string())
a = y.mean(axis=1)
print("  the market's next 8 h by the view's place:", {k: round(v, 3) for k, v in a.groupby(pd.cut(s, [0, .05, .2, .5, .8, .95, 1]).astype(str)).mean().items()})
q = x[r > .9]
d = q.groupby(q.index.normalize()).mean()
rng = np.random.default_rng(0)
i = (rng.integers(0, len(d) - 5 + 1, (4000, len(d) // 5 + 1))[:, :, None] + np.arange(5)).reshape(4000, -1)[:, :len(d)]
print(f"  strongest tenth: {q.mean():+.3f} net a trade on {len(d)} days, CI95 of the days {np.quantile(d.to_numpy()[i].mean(1), .025):+.3f} to {np.quantile(d.to_numpy()[i].mean(1), .975):+.3f}; without its best 5 % of days {d[d < d.quantile(.95)].mean():+.3f}; longest run of lost days {P.Q.in_runs(d)[1]}")
