"""TIMING-L failure reading (rule C7), after JUDGED was read: where the frozen book earns and loses. ``tm_why.py
ROOT``."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tm_book as B
import tm_data as D
import tm_read as R

root = Path(sys.argv[1])
with open(root / "timing.pkl", "rb") as fh:
    d = pickle.load(fh)
fc, ALL = R.forecasts(root), (R.DEV[0], R.JUDGED[1])
half = lambda i: [f"{t.year}H{1 + (t.month > 6)}" for t in i]  # noqa: E731
lr = np.log1p(d["mkt"])
nxt = {h: lr.rolling(h).sum().shift(-(h - 1)) * 100 for h in D.HORIZONS}
f = fc["ens"]["2"]
sig = B.signal(f, 0.2)
t = R.cut(
    pd.DataFrame(
        {
            "f": f,
            "s": sig,
            "r": nxt[2],
            "y": d["y"][2],
            **{
                k: d["x"][k]
                for k in ("mkt_r6", "mkt_r42", "mkt_r180", "mkt_dd180", "turn6", "mkt_vr", "fund7d", "taker6")
            },
        }
    ),
    ALL,
)
t["half"] = half(t.index)
print("1. PER HALF-YEAR: % per 8 h hold, signal rows against all rows (gross; a round trip costs 0.16 %)")
g = t.groupby("half")
on = t[t.s == 1].groupby("half")
print(
    pd.DataFrame(
        {
            "IC ens": g.apply(lambda x: x.f.corr(x.y)),
            **{
                f"IC {a}": g.apply(lambda x, a=a: fc[a]["2"].reindex(x.index).corr(x.y))
                for a in ("ridge", "lgb", "set")
            },
            "all rows": g.r.mean(),
            "signal": on.r.mean(),
            "n": on.r.count(),
            "hit": on.r.apply(lambda x: (x > 0).mean()),
            "sd 8h": g.r.std(),
            "IC -r6": g.apply(lambda x: -x.mkt_r6.corr(x.y)),
            "IC turn6": g.apply(lambda x: x.turn6.corr(x.y)),
            "IC taker6": g.apply(lambda x: x.taker6.corr(x.y)),
            "IC r180": g.apply(lambda x: x.mkt_r180.corr(x.y)),
        }
    )
    .round(3)
    .to_string()
)
print("\n2. ERROR MAP of the signal rows (excess over all rows of the same half-year, %), DEV+2024 | 2025 on")
t["ex"] = t.r - g.r.transform("mean")
late = t.index >= "2025-07-01"
s1 = t.s == 1
for name, key in {
    "after 24 h": pd.cut(t.mkt_r6, [-99, -1, 1, 99], labels=["fall", "flat", "rise"]),
    "30-day trend": pd.cut(t.mkt_r180, [-99, -0.5, 0.5, 99], labels=["down", "flat", "up"]),
    "7-day volatility": pd.cut(t.mkt_vr, [-99, -0.3, 0.3, 99], labels=["calm", "usual", "wild"]),
    "hour": pd.Series(t.index.hour, t.index),
    "weekend": pd.Series(t.index.day_of_week >= 5, t.index),
}.items():
    a, b = (t[s1 & m].groupby(key[s1 & m], observed=True).ex.agg(["mean", "count"]).round(2) for m in (~late, late))
    print(
        name, "|", a.join(b, lsuffix=" before 2025H2", rsuffix=" after", how="outer").to_string().replace("\n", "\n   ")
    )
e = B.exposure(sig * B.size(d), 2)
net = B.account(e, d)["net"]
x = R.cut(B.days(net), R.JUDGED) * 100
print(
    "\n3. WORST DAYS of JUDGED:",
    {
        str(k.date()): (round(v, 1), round((np.expm1(lr[str(k.date())].sum())) * 100, 1))
        for k, v in x.nsmallest(10).items()
    },
    "(book %, basket %)",
)
print("\n4. BIAS: exposure by half-year", R.cut(e, ALL).groupby(half(R.cut(e, ALL).index)).mean().round(2).to_dict())
print("\n5. COVERAGE: % per hold by strength of the forecast (its rank in its last 365 days)")
rk = R.cut(f.rolling(B.YEAR, min_periods=B.MIN_HIST).rank(pct=True), ALL)
cell = pd.cut(rk, [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 1])
print(
    pd.DataFrame(
        {
            k: t.r[m].groupby(cell[m], observed=True).mean()
            for k, m in {
                "2022-23": t.index < "2024",
                "2024-25H1": (t.index >= "2024") & ~late,
                "2025H2-26H1": late,
            }.items()
        }
    )
    .round(3)
    .to_string()
)
print("\n6. ALL 36 VARIANTS ON JUDGED (information; they cannot replace the pick): net Sharpe, not sized")
rows = [
    {
        "arm": a,
        "h": h,
        "q": q,
        "sr": B.sharpe(R.cut(B.days(B.account(B.exposure(B.signal(v[str(h)], q), h), d)["net"]), R.JUDGED)),
        "last year": B.sharpe(B.days(B.account(B.exposure(B.signal(v[str(h)], q), h), d)["net"]).loc["2025-07":]),
    }
    for a, v in fc.items()
    for h in D.HORIZONS
    for q in R.QS
]
print(pd.DataFrame(rows).pivot_table(index=["arm", "h"], columns="q", values=["sr", "last year"]).round(2).to_string())
