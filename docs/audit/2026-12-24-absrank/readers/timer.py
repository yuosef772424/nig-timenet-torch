"""The market timer in the ABSRANK nets (information): is it the one of N9, is it the trend, does it add beside N9?
``python timer.py ROOT RUNS LONGTRAIN N9_SIGNAL.csv`` from the repo root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "lab/n9"]
import beside as N  # noqa: E402
import xs_absrank_read as A  # noqa: E402
import xs_overlay as O  # noqa: E402

B, X, E, J = A.B, A.X, A.E, A.J
root, runs, base, sig = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
m, ids = X.load(root), (0, 1, 2)
uni = X.universe(m)
days, held = uni.index, uni.div(uni.sum(axis=1), axis=0).fillna(0.0)
SPAN = N.SPAN
day = (m["px"].shift(-1) / m["px"] - 1).mul(held).sum(axis=1)
known = (m["c"] / m["c"].shift(1) - 1).where(uni).mean(axis=1).fillna(0.0)


def net(w):
    return (B.pnl(w, m)["net"] * 100).loc[SPAN]


def place(level):
    return level.rolling(180, min_periods=60).rank(pct=True).rolling(5, min_periods=1).mean().fillna(0.0)


def level(name):
    raw = []
    for s in ids:
        parts = [A.xs_read.gpu_arms(runs / k, days, uni.columns, name) for k in ("early", "judged")]
        key = f"{name}_s{s}".upper()
        raw.append(parts[0][key].combine_first(parts[1][key]).where(uni))
    return (sum(raw) / len(raw)).mean(axis=1)


raw = pd.read_csv(sig, index_col=0, parse_dates=True)
lev = {a: level(n) for a, n in A.ARMS.items()}
for n in (5, 20, 60):
    lev[f"trend {n} d"] = known.rolling(n).sum()
lev["fall 5 d"] = -known.rolling(5).sum()
e = {k: place(v) for k, v in lev.items()}
e["N9 3 d"] = (N.exposure(raw["m18_s2"], days) + N.exposure(raw["m18_s3"], days)) / 2
book = B.weights(E.mean_rank(E.seeds(base, uni, "direct158mse", ids)), m, uni)
b, basket = net(book), net(held)
print("mean exposure, TIMING % a day over the same mean held flat, its Sharpe, and NOW with it at a mean size of 5 %")
size = {k: 0.05 / float(v.loc[SPAN].mean()) for k, v in e.items()}
extra = {}
for k, v in e.items():
    x, flat = net(held.mul(v, axis=0)), net(held * float(v.loc[SPAN].mean()))
    d = x - flat
    extra[k] = d
    lo, hi = J.ci95(d.to_numpy(), 10)
    both = net(book + held.mul(v * size[k], axis=0))
    print(f"  {k:11s} {v.loc[SPAN].mean():.2f}  {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  timer alone Sharpe "
          f"{O.sharpe(x.to_numpy()):.2f}  NOW {O.sharpe(b.to_numpy()):.2f} to {O.sharpe(both.to_numpy()):.2f}, max DD "
          f"{E.line(both / 100)['maxdd']:.1f}", d.groupby(d.index.year).mean().round(3).to_dict())
two = net(book + held.mul((e["NONE"] * size["NONE"] + e["N9 3 d"] * size["N9 3 d"]) / 2, axis=0))
print(f"  NONE and N9, half of each: NOW to {O.sharpe(two.to_numpy()):.2f};",
      f"the basket alone {O.sharpe(basket.to_numpy()):.2f}")
print("\nrank correlation of the exposures")
print(pd.DataFrame({k: v.loc[SPAN] for k, v in e.items()}).corr("spearman").round(2).to_string())
print("\ntiming of NONE left after the other timers (daily regression, % a day)")
y = extra["NONE"].to_numpy()
M = np.column_stack([np.ones(len(b)), *[extra[k] for k in ("trend 5 d", "trend 20 d", "N9 3 d")]])
c = np.linalg.lstsq(M, y, rcond=None)[0]
rest = y - M[:, 1:] @ c[1:]
print("  slopes trend 5, trend 20, N9:", c[1:].round(2), f" left {rest.mean():+.4f} CI95",
      [round(float(v), 4) for v in J.ci95(rest, 10)])
