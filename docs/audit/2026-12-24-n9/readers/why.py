"""After the reading of Round N9, information only: is it the target or the holding time, and what is left after
funding, a dearer trade and without the wild days? Beside read_n9.py:
``python why.py CANDLES OLD_RUN_DIR NEW_RUNS XSROOT``."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import read_n9 as N

from nig_timenet_torch.eval.account import account_curve

cc, old, new, xs = (Path(p) for p in sys.argv[1:5])
TAB = {}


def r_table(s, k, part):
    if (s, k, part) not in TAB:
        t = pd.read_parquet(old / f"out_s{s}/fold_{k:03d}_seed_{s}/battery_table_{part}.parquet",
                            columns=["end_time", "coin", "mu", "y_ret"])
        TAB[s, k, part] = t.rename(columns={"end_time": "time"})
    return TAB[s, k, part]


def n_table(arm, s, k, part):
    t = pd.read_parquet(new / arm / f"s{s}" / f"{k}_{part}.parquet")
    return t.assign(time=pd.to_datetime(t["timestamp"]).dt.tz_localize(None) + N.STEP, coin=t["asset"])


raw = {}
for s in (2, 3):
    raw["R", s] = pd.concat([N.breadth(r_table(s, k, "val"), r_table(s, k, "test")) for k in range(7)])
    for arm in ("m2", "m18"):
        raw[arm, s] = pd.concat([N.breadth(n_table(arm, s, k, "val"), n_table(arm, s, k, "test")) for k in range(7)])
rows = pd.concat([r_table(2, k, "test") for k in range(7)])
r = rows[np.isfinite(rows["y_ret"])].groupby("time")["y_ret"].mean().sort_index()
basket = r.to_frame("basket")
names = sorted(set(rows["coin"]))
close = pd.DataFrame({c: pd.read_parquet(cc / f"{c}_4h_hlcqv.parquet", columns=["close"])["close"] for c in names})
close.index = close.index.tz_localize(None) + N.STEP
past = (close / close.shift(6) - 1).rename_axis(index="time", columns="coin").stack().rename("move")
dip = [N.breadth(*(r_table(2, k, p)[["time", "coin"]].join(past, on=["time", "coin"])
                   .rename(columns={"move": "mu"}) for p in ("val", "test")), top=False) for k in range(7)]
raw["DIP", 2] = raw["DIP", 3] = pd.concat(dip)
fund = {}
for f in (xs / "fund").glob("*.parquet"):
    if f.stem in names:
        g = pd.read_parquet(f)
        t = pd.to_datetime(g["calc_time"].astype("int64"), unit="ms").dt.floor("D")
        fund[f.stem] = g["last_funding_rate"].astype(float).groupby(t.to_numpy()).sum()
rate = pd.DataFrame(fund).mean(axis=1) * 100                       # % a day of the mean coin; above 0 a long pays
print("funding of the basket, % a day", round(float(rate.loc["2023":"2026-06"].mean()), 4), "coins", len(fund))


def daily(e, cost):
    eq = account_curve(e.reindex(basket.index).fillna(0.0).to_frame("basket"), basket, cost, N.BOOKS, N.STEP)
    d = eq.resample("D").last().ffill()
    return (d / d.shift(1).fillna(1.0) - 1) * 100


one, day, line = pd.Series(1.0, r.index), {}, {}
for name in ("R", "m2", "m18", "DIP"):
    for bars in (2, 18):
        e = (N.held(raw[name, 2], bars) + N.held(raw[name, 3], bars)) / 2
        x, dear, flat = daily(e, 0.0008), daily(e, 0.0015), daily(one * e.mean(), 0.0008)
        paid = (e.resample("D").mean() * rate).reindex(x.index).fillna(0.0)
        d = x - flat
        idx = N.blocks(len(d))
        lo, hi = np.quantile(d.to_numpy()[idx].mean(axis=1), [0.0125, 0.9875])
        key = f"{name} held {bars * 4} h"
        day[key] = x
        s = np.sort(x.to_numpy())
        k = int(0.05 * len(s))
        line[key] = {"net": x.mean(), "sharpe": N.sharpe(x.to_numpy()),
                     "after funding": N.sharpe((x - paid).to_numpy()), "at 0.15 %": N.sharpe(dear.to_numpy()),
                     "timing": d.mean(), "lo": lo, "hi": hi,
                     "largest exposure": e.max(), "turnover a day": e.diff().abs().sum() / len(x),
                     "without 5 % best and worst": s[k:-k].mean(),
                     **{int(y): g.mean() for y, g in d.groupby(d.index.year)}}
print(pd.DataFrame(line).T.round(3).to_string())
print("\npaired Sharpe [CI95]")
for a, b in (("m18 held 72 h", "R held 72 h"), ("m18 held 72 h", "m2 held 72 h"), ("m18 held 72 h", "DIP held 72 h"),
             ("m2 held 8 h", "R held 8 h"), ("m2 held 72 h", "R held 72 h"), ("m18 held 8 h", "R held 8 h")):
    x, y = day[a].to_numpy(), day[b].to_numpy()
    idx = N.blocks(len(x))
    lo, hi = np.quantile(N.sharpe(x[idx]) - N.sharpe(y[idx]), [0.025, 0.975])
    print(f"  {a} less {b}: {N.sharpe(x) - N.sharpe(y):+.2f} [{lo:+.2f}, {hi:+.2f}]")
print("\ncorrelation of the daily returns\n" + pd.DataFrame(day).corr().round(2).to_string())
for key in ("R held 72 h", "m18 held 72 h"):
    q = day[key].groupby(day[key].index.to_period("Q")).sum()
    print(key, "quarters above 0:", int((q > 0).sum()), "of", len(q), q.round(1).to_dict())
