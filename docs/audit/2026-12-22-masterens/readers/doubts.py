# ruff: noqa: E501
"""Round MASTERENS, after the registered reading: what the mean of the four seeds earns from. Not registered, decides nothing.
``python doubts.py ROOT RUNS`` from the checkout's root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

m = X.load(sys.argv[1])
uni = X.universe(m)
one = E.seeds(Path(sys.argv[2]), uni)
sig, span = E.mean_rank(one), slice(R.EARLY[0], R.JUDGED[1])
w = B.weights(sig, m, uni)
p, ret = B.pnl(w, m).loc[span], (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
n = p["net"]
r2 = {k: round(float(v), 4) for k, v in (p.mean() * 100).items()}
print("days", len(n), "parts, % a day", r2, "turnover", round(-p["cost"].mean() / B.COST, 3))
g = w.loc[span].abs().sum(axis=1)
print("gross exposure mean", round(g.mean(), 3), "max", round(g.max(), 3), "coins a side", (w.loc[span] > 0).sum(axis=1).mean().round(1))
print("break-even cost per side, %", round((p["gross"] + p["fund"]).mean() / (-p["cost"].mean() / B.COST) * 100, 3))
for k, v in (("long", w.clip(lower=0)), ("short", w.clip(upper=0))):
    x = (v * ret - v * m["fund"]).sum(axis=1).loc[span]
    print(k, "leg before cost, % a day", round(x.mean() * 100, 4), {str(y): round(z * 100, 1) for y, z in x.groupby(x.index.year).sum().items()})
basket = ret.where(uni).mean(axis=1).loc[n.index]
print("market up days", round(n[basket > 0].mean() * 100, 4), "down days", round(n[basket <= 0].mean() * 100, 4))
s = n.sort_values()
print("net without the best 5/10/20 days", [round(s[:-k].mean() * 100, 4) for k in (5, 10, 20)], "worst five days", (s[:5] * 100).round(2).to_dict())
for d in (1, 2, 3):
    x = B.pnl(w.shift(d).fillna(0.0), m)["net"].loc[span]
    print(f"book entered {d} day(s) late: net", round(x.mean() * 100, 4), "sharpe", round(x.mean() / x.std() * 365 ** .5, 2))
for c in (0.0015, 0.002, 0.003):
    print("cost", c, "net", round(B.pnl(w, m, c)["net"].loc[span].mean() * 100, 4))
qv = m["qv"].rolling(30, min_periods=25).median().where(uni).rank(axis=1, pct=True)
for lo, hi in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)):
    u = uni & (qv > lo) & (qv <= hi)
    print(f"book inside turnover {lo:.2f}-{hi:.2f}: net", round(B.pnl(B.weights(sig, m, u), m)["net"].loc[span].mean() * 100, 4))
print("per year %", {str(y): round(z * 100, 1) for y, z in n.groupby(n.index.year).sum().items()})
print("correlation of the P&L with", {k: round(n.corr(B.pnl(B.weights(v, m, uni), m)["net"].loc[span]), 3) for k, v in R.rules(m).items()})
ranks = [o.loc[span] for o in one]
print("seed agreement", [round(a.corrwith(b, axis=1).mean(), 2) for i, a in enumerate(ranks) for b in ranks[i + 1:]])
q4 = (w * ret - w * m["fund"]).loc["2025-10-01":"2025-12-31"].sum().sort_values()
print("2025Q4, worst coins %", (q4[:5] * 100).round(2).to_dict(), "worst days", (n.loc["2025-10-01":"2025-12-31"].sort_values()[:4] * 100).round(2).to_dict())
rng, own = np.random.default_rng(0), []
for _ in range(20):
    z = pd.DataFrame(np.where(sig.notna(), rng.normal(size=sig.shape), np.nan), sig.index, sig.columns).ewm(span=5).mean().where(sig.notna())
    own.append(B.pnl(B.weights(z, m, uni), m)["net"].loc[span].mean() * 100)
print("20 random smooth signals, net: mean", round(np.mean(own), 4), "max", round(max(own), 4))
