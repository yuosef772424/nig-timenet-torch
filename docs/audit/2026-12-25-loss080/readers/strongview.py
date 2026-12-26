"""Round LOSS080, part E: ``python -W ignore .../strongview.py TABLE.parquet`` with time, coin, mu, y_ret, seed, part (val or test)."""
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers"]
import bad_read as Q  # noqa: E402

COST, SHARE = 0.16, 0.20
f = pd.read_parquet(sys.argv[1])
f["coin"], f["part"] = f["coin"].astype(str), f["part"].astype(str)
views, sigs, ups = [], [], []
for s, g in f.groupby("seed"):
    m = g.pivot(index="time", columns="coin", values="mu").astype(np.float64).sort_index()
    centre = g[g["part"] == "val"].groupby("time")["mu"].mean().astype(np.float64).mean()
    views.append(m.mean(axis=1) - centre)
    sigs.append(m.rank(axis=1, pct=True))
    ups.append(m.gt(centre).where(m.notna()).mean(axis=1))
view, sig, up = sum(views) / len(views), sum(sigs) / len(sigs), sum(ups) / len(ups)
place = view.abs().rolling(1000, min_periods=300).rank(pct=True)
one = f[(f["seed"] == f["seed"].min()) & (f["part"] == "test")]
y = 100 * one.pivot(index="time", columns="coin", values="y_ret").astype(np.float64).sort_index()
view, sig, up, place = (v.reindex(y.index) for v in (view, sig.reindex(columns=y.columns), up, place))


def book(share_up: pd.Series) -> pd.Series:
    s = sig.where(y.notna())
    n = np.round(s.notna().sum(axis=1) * SHARE)
    kb = np.round(n * share_up).to_numpy()[:, None]
    buy = s.rank(axis=1, ascending=False, method="first").to_numpy() <= kb
    sell = s.rank(axis=1, method="first").to_numpy() <= n.to_numpy()[:, None] - kb
    return ((y.where(buy).fillna(0) - y.where(sell).fillna(0)).sum(axis=1) / n - COST).where(n > 0)


market, tilt, fixed = y.mean(axis=1), book(up), book(pd.Series(0.5, y.index))
r = Q.boot_corr(view.to_numpy(), market.to_numpy(), 0.95, 60, 1000)
print(f"{len(y)} moments, {y.index[0]} .. {y.index[-1]}, {y.notna().sum(axis=1).mean():.0f} coins, seeds {len(views)}; the market's 8 hours {market.mean():+.3f} %; rank IC {sig.corrwith(y, axis=1, method='spearman').mean():.3f}")
print(f"view against the market: {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]")
rows = {}
for k, i in {"all": place.notna(), "strongest 10 %": place > .90, "STRONGEST 5 %": place > .95}.items():
    d = tilt[i].groupby(tilt[i].index.normalize()).mean()
    rows[k] = {"moments": int(i.sum()), "days": len(d), "TILT net": tilt[i].mean(), "FIXED net": fixed[i].mean(), "moments won %": 100 * (tilt[i] > 0).mean(), "called up": 100 * up[i].mean(), "market": market[i].mean(),
               "worst day": d.min(), "best day": d.max(), "longest lost": Q.in_runs(d)[1] if (d < 0).any() else 0}
t = pd.DataFrame(rows).T
print(t.round(3).to_string())
x = tilt[place > .95]
print("traded days:", {str(k.date()): (len(v), round(v.mean(), 2)) for k, v in x.groupby(x.index.normalize())})
e = t.loc["STRONGEST 5 %"]
print("STRONGVIEW", "UNDECIDED" if e["moments"] < 15 else "HOLDS" if e["TILT net"] > max(0, e["FIXED net"]) and r[0] > 0 else "DOES NOT HOLD")
