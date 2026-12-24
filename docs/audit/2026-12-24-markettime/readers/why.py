"""After the verdict of MARKETTIME, no rule: what the exposure follows, when it is wrong, what it adds to our book.
``why.py ROOT RUNS LONGTRAIN_RUNS``"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[4] / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_time_read as T  # noqa: E402

root, runs = sys.argv[1], Path(sys.argv[2])
m = X.load(root)
uni = X.universe(m)
u, days, four = uni.to_numpy(), uni.index, T.SPANS["four years"]
basket = uni.div(uni.sum(axis=1), axis=0).fillna(0.0)
r = np.log(m["c"]).diff().where(uni).mean(axis=1)
btc = np.log(m["c"]["BTCUSDT"]).diff()


def level_of(arm: str, s: int):
    def level(q, mask: np.ndarray) -> np.ndarray:
        z = np.load(runs / f"{arm}_s{s}" / f"{q}.npz")
        te = (days >= q.start_time) & (days <= q.end_time)
        with np.errstate(all="ignore"):
            return np.nanmean(np.where(u[mask], z["te"] if mask[te].any() else z["va"], np.nan), axis=1)
    return level


def net(e: pd.Series) -> pd.Series:
    return (B.pnl(basket.mul(e, axis=0), m)["net"] * 100).loc[four].dropna()


def line(name: str, x: pd.Series) -> None:
    v = E.line(x / 100)
    print(f"  {name:34s} {x.mean():+.4f}  Sharpe {v['sr_year']:.2f}  max DD {v['maxdd']:.1f}")


facts = {"last 5 days": r.rolling(5).sum(), "last 20 days": r.rolling(20).sum(), "last 60 days": r.rolling(60).sum(),
         "BTC last 20 days": btc.rolling(20).sum(), "volatility 20 days": r.rolling(20).std(),
         "breadth above 20-day mean": (m["c"] > m["c"].rolling(20).mean()).where(uni).mean(axis=1),
         "funding 5 days": m["fund"].where(uni).mean(axis=1).rolling(5).mean()}
ours = E.mean_rank(E.seeds(Path(sys.argv[3]), uni, "direct158mse", (0, 1, 2, 3, 4, 5)))
daily = (B.pnl(B.weights(ours, m, uni), m)["net"] * 100).loc[four].dropna()
for arm in ("own", "market"):
    e = sum(T.exposure(level_of(arm, s), days) for s in T.SEEDS) / 2
    n = net(e)
    d = (n - net(pd.Series(e.loc[four].mean(), days))).dropna()
    print(f"\n=== {arm}: the exposure's rank correlation with what was known")
    print(" ", {k: round(float(e.loc[four].corr(v.rolling(5).mean().loc[four], method="spearman")), 2)
                for k, v in facts.items()})
    q = d.groupby(d.index.to_period("Q")).sum().round(1)
    print("  timing by quarter, % of capital", {str(k): float(v) for k, v in q.items()}, f"above 0: {(q > 0).sum()}/16")
    s = d.sort_values()
    k = round(len(s) * 0.05)
    print(f"  timing without the best and worst 5 % of days {s.iloc[k:-k].mean():+.4f}; "
          f"without the best 10 days {s.iloc[:-10].mean():+.4f}")
    print("  best days", {str(i.date()): round(float(v), 1) for i, v in s.iloc[-4:].items()},
          "worst", {str(i.date()): round(float(v), 1) for i, v in s.iloc[:4].items()})
    held = pd.qcut(e.loc[d.index], 4, labels=False)
    move = (m["px"].shift(-1) / m["px"] - 1).where(uni).mean(axis=1).loc[d.index] * 100
    print("  the basket's next day by quarter of exposure, low to high", move.groupby(held).mean().round(3).to_dict())
    print(f"  beside our six-seed daily book (correlation {n.corr(daily):+.2f}; with TIMING {d.corr(daily):+.2f})")
    line("daily book alone", daily)
    for a in (0.1, 0.2, 0.3):
        line(f"plus the timed basket at {a:.0%}", daily + a * n)
        line(f"plus the flat basket at {a:.0%}", daily + a * net(pd.Series(e.loc[four].mean(), days)))
    centred = (net(e - e.loc[four].mean()))
    line("plus long / short timing at 20 %", daily + 0.2 * centred)

print("\n=== one-line trend timers under the same rule, and the arms less the 60-day one")
own = {}
for k in (30, 60, 90):
    v = r.rolling(k).sum().to_numpy()
    e = T.exposure(lambda q, mask, v=v: v[mask], days)
    d = own[k] = (net(e) - net(pd.Series(e.loc[four].mean(), days))).dropna()
    lo, hi = T.interval(d.to_numpy(), 0.975)
    print(f"  trend {k} days: TIMING {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]",
          d.groupby(d.index.year).mean().round(3).to_dict())
for arm in ("own", "market"):
    e = sum(T.exposure(level_of(arm, s), days) for s in T.SEEDS) / 2
    d = (net(e) - net(pd.Series(e.loc[four].mean(), days))).dropna()
    lo, hi = T.interval((d - own[60]).to_numpy(), 0.975)
    print(f"  {arm} less trend 60: {(d - own[60]).mean():+.4f} [{lo:+.4f}, {hi:+.4f}]",
          f" correlation {d.corr(own[60]):+.2f}")
