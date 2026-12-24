"""After the look of H8TRAIN (no rule): what the net learned and why it does not pay. ``why.py ROOT RUNS RIDGE.pkl``"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[4] / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402
import xs_h8_read as Q  # noqa: E402

m4 = H.bars(sys.argv[1])
m, uni = H.grid(m4, sys.argv[1])
late, _ = H.grid(m4, sys.argv[1], late=True)
s = E.seeds(Path(sys.argv[2]), uni, "master", (2,))[0]
ridge = pd.read_pickle(sys.argv[3]).reindex(index=uni.index, columns=uni.columns)
ridge = ridge.where(s.notna()).rank(axis=1, pct=True)
y, four = H.label(m, uni).where(s.notna()), H.SPANS["FOUR YEARS"]
lc = np.log(m["c"])
known = {"ridge": ridge, "last 8 h": lc.diff(), "last 24 h": lc.diff(3), "last 5 days": lc.diff(15),
         "volatility 60 d": lc.diff().rolling(180, min_periods=120).std(), "funding just paid": m["fund"].shift(1)}
for n, f in known.items():
    c = {k: round(B.rank_ic(s, f.where(s.notna())).loc[v].mean(), 3) for k, v in H.SPANS.items()}
    print(f"rank correlation of the score with {n:18s}", c)
rel, dec = y.sub(y.mean(axis=1), axis=0) * 100, np.ceil(s * 10)
print("\nmean 8 h return over the basket by tenth of the score, %, and the share above the basket")
for n, v in H.SPANS.items():
    g = [rel.where(dec == k).loc[v].stack().dropna() for k in range(1, 11)]
    print(n, [round(x.mean(), 3) for x in g], [round((x > 0).mean(), 3) for x in g[::9]])
print("\nfour years, gross and turnover: net trained, ridge, the mean of both ranks")
for n, k in (("net", s), ("ridge", ridge), ("both", (s + ridge) / 2)):
    print(n, Q.table(Q.books(k, m, uni), m, four)[["gross", "fund", "cost", "net"]].round(3).to_dict("index"))
w = Q.books(s, m, uni)
hard = {n: Q.table(w, late, v)[["gross", "net"]] for n, v in H.SPANS.items()}
print("\nthe same positions traded four hours later\n", pd.concat(hard, axis=1).round(3).to_string())
r = m["px"].shift(-1) / m["px"] - 1
r = r.sub(r.where(uni).mean(axis=1), axis=0).fillna(0)
one = w["8 h"]
for n, v in H.SPANS.items():
    a = {k: round(H.daily(((one.clip(*c) * r).sum(axis=1)).to_frame())[0].loc[v].mean() * 100, 3) for k, c in
         (("long", (0, None)), ("short", (None, 0)))}
    h = (one * r).sum(axis=1).loc[v]
    print(n, "gross over the basket by leg", a, "by hour", (h.groupby(h.index.hour).mean() * 100).round(3).to_dict())
g = (one * r).loc[four].sum() * 100
print("coins: best", g.nlargest(4).round(1).to_dict(), "worst", g.nsmallest(4).round(1).to_dict(),
      "sum", round(g.sum(), 1))
