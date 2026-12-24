"""After the reading of Round ABSRANK, information only: does an absolute forecast time the market, what does a mix with
the present model give, and how much hangs on one quarter? ``python why.py ROOT RUNS LONGTRAIN`` from the repo root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs"]
import xs_absrank_read as A  # noqa: E402
import xs_overlay as O  # noqa: E402

B, X, E, J = A.B, A.X, A.E, A.J
root, runs, base = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
m, ids = X.load(root), (0, 1, 2)
uni, four = X.universe(m), J.SPANS["four years"]
held = uni.div(uni.sum(axis=1), axis=0).fillna(0.0)


def net(w):
    return (B.pnl(w, m)["net"] * 100).loc[four]


def line(name, x):
    v = E.line(x / 100)
    print(f"  {name:26s} {x.mean():+.4f} Sharpe {v['sr_year']:.2f} max DD {v['maxdd']:.1f}",
          x.groupby(x.index.year).mean().round(3).to_dict())


rank = {"NOW": E.mean_rank(E.seeds(base, uni, "direct158mse", ids))}
rank |= {a: E.mean_rank(E.seeds(runs, uni, n, ids)) for a, n in A.ARMS.items()}
w = {k: B.weights(s, m, uni) for k, s in rank.items()}
day = {k: net(v) for k, v in w.items()}
print("the books, and half of the capital in each of two")
for k in rank:
    line(k, day[k])
for k in A.ARMS:
    line(f"NOW and {k}, half each", net((w["NOW"] + w[k]) / 2))
print("\nwithout its best quarter")
for k, x in day.items():
    q = x.groupby(x.index.to_period("Q")).sum()
    print(f"  {k}: {x[x.index.to_period('Q') != q.idxmax()].mean():+.4f} without {q.idxmax()} ({q.max():+.1f} %)")
print("\nthe legs over the basket, % a day")
over = (m["px"].shift(-1) / m["px"] - 1)
over = over.sub(over.where(uni).mean(axis=1), axis=0).fillna(0.0)
for k, v in w.items():
    print(f"  {k}: long {(v.clip(lower=0) * over).sum(axis=1).loc[four].mean() * 100:+.3f}"
          f"  short {(v.clip(upper=0) * over).sum(axis=1).loc[four].mean() * 100:+.3f}")
print("\nTHE TIMER: the place of the day's mean forecast in its own last 180 days, held 5 days, long only")
for a, name in A.ARMS.items():
    raw = []
    for s in ids:
        parts = [A.xs_read.gpu_arms(runs / k, uni.index, uni.columns, name) for k in ("early", "judged")]
        key = f"{name}_s{s}".upper()
        raw.append(parts[0][key].combine_first(parts[1][key]).where(uni))
    level = (sum(raw) / len(raw)).mean(axis=1)
    e = level.rolling(180, min_periods=60).rank(pct=True).rolling(5, min_periods=1).mean()
    span = slice(e.loc[four].first_valid_index(), four.stop)
    e = e.fillna(0.0)
    x = net(held.mul(e, axis=0)).loc[span]
    flat = net(held * float(e.loc[span].mean())).loc[span]
    d = (x - flat).to_numpy()
    lo, hi = J.ci95(d, 10)
    v, blind = e.loc[span].to_numpy(), []
    for k in np.random.default_rng(0).integers(30, len(v) - 30, 100):
        f = pd.Series(0.0, uni.index)
        f.loc[span] = np.roll(v, k)
        blind.append((net(held.mul(f, axis=0)).loc[span] - flat).mean())
    b = day["NOW"].loc[span]
    both = net(w["NOW"] + held.mul((e - 0.5).where(e.index >= span.start, 0.0) * 0.2, axis=0)).loc[span]
    win = (d.mean() > np.array(blind)).mean()
    print(f"  {a}: TIMING {d.mean():+.4f} CI95 [{lo:+.4f}, {hi:+.4f}], beats {win:.0%} of the moved copies; beside NOW "
          f"at 20 %: Sharpe {O.sharpe(b.to_numpy()):.2f} to {O.sharpe(both.to_numpy()):.2f}",
          pd.Series(d, x.index).groupby(x.index.year).mean().round(3).to_dict())
