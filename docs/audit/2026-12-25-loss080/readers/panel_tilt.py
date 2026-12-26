"""Round LOSS080, part D: the direction rule on the panel arm's saved walk-forward forecasts. ``python -W ignore .../panel_tilt.py SLIM.parquet``
SLIM: time, coin, mu, y_ret (the next 8 hours), fold, seed, centre (mean forecast of the fold's validation moments)."""
import sys

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers"]
import bad_read as Q  # noqa: E402

COST, SHARE = 0.16, 0.20
f = pd.read_parquet(sys.argv[1])
f["coin"] = f["coin"].astype(str)
y = 100 * f[f["seed"] == 0].pivot(index="time", columns="coin", values="y_ret").astype(np.float64)
mu = {s: g.pivot(index="time", columns="coin", values="mu").astype(np.float64) for s, g in f.groupby("seed")}
mid = {s: g.groupby("time")["centre"].first() for s, g in f.groupby("seed")}
fold = f.groupby("time")["fold"].first()
cut = y.index[len(y) // 2].normalize()
HALVES = {"first half": slice(None, cut - pd.Timedelta("4h")), "second half": slice(cut, None)}


def book(sig: pd.DataFrame, up: pd.Series, gain: pd.DataFrame) -> pd.Series:
    s = sig.where(gain.notna())
    n = np.round(s.notna().sum(axis=1) * SHARE)
    kb = np.round(n * up).to_numpy()[:, None]
    buy = s.rank(axis=1, ascending=False, method="first").to_numpy() <= kb
    sell = s.rank(axis=1, method="first").to_numpy() <= n.to_numpy()[:, None] - kb
    return ((gain.where(buy).fillna(0) - gain.where(sell).fillna(0)).sum(axis=1) / n - COST).where(n > 0)


def line(x: pd.Series) -> dict:
    d = x.groupby(x.index.normalize()).mean()
    return {"a trade": x.mean(), "before cost": x.mean() + COST, **{h: x.loc[s].mean() for h, s in HALVES.items()}, "days lost %": 100 * (d < 0).mean(), "longest": Q.in_runs(d)[1], "worst run": Q.runs(d)["sum"].min()}


def read(name: str, mu: dict, gain: pd.DataFrame, block: int) -> pd.DataFrame:
    up = sum(m.gt(mid[s].reindex(m.index), axis=0).where(m.notna()).mean(axis=1) for s, m in mu.items()) / len(mu)
    level = sum(m.mean(axis=1) - mid[s].reindex(m.index) for s, m in mu.items()) / len(mu)
    sig, market = sum(m.rank(axis=1, pct=True) for m in mu.values()) / len(mu), gain.mean(axis=1)
    j = level.notna() & market.notna()
    ic = sig.corrwith(gain, axis=1, method="spearman").mean()
    print(f"\n== {name}: {j.sum()} moments, {sig.notna().sum(axis=1).mean():.0f} coins, rank IC {ic:.3f}; calls up {100 * up.mean():.0f} % of the coins (10th to 90th {100 * up.quantile(.1):.0f} to {100 * up.quantile(.9):.0f}), "
          f"rose {100 * (gain > 0).where(gain.notna()).mean(axis=1).mean():.0f} %")
    c = {h: Q.boot_corr(level[j].loc[s].to_numpy(), market[j].loc[s].to_numpy(), 0.95, block, 1000) for h, s in {"all": slice(None), **HALVES}.items()}
    print("forecast against the market:", *(f"{h} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for h, v in c.items()))
    one = {f"seed {s}": (m.mean(axis=1) - mid[s].reindex(m.index))[j].corr(market[j], method="spearman") for s, m in mu.items()}
    print("each seed:", {k: round(v, 3) for k, v in one.items()}, "| by fold:", {int(k): round(level[g.index].corr(market[g.index], method="spearman"), 2) for k, g in fold.reindex(level.index).dropna().groupby(fold)})
    books = {"TILT": book(sig, up, gain)[j], "FIXED": book(sig, pd.Series(0.5, sig.index), gain)[j]}
    t = pd.DataFrame({k: line(x) for k, x in books.items()} | {"all buys": line((market - COST)[j])}).T
    print(t.round(3).to_string())
    print("by fold\n" + pd.DataFrame({k: x.groupby(fold.reindex(x.index)).mean() for k, x in books.items()}).T.round(2).to_string())
    knows = c["all"][1] > 0 and all(c[h][0] > 0 for h in HALVES)
    works = knows and all(t.loc["TILT", h] > max(0, t.loc["FIXED", h]) for h in HALVES)
    print("KNOWS" if knows else "DOES NOT KNOW", "|", "WORKS" if works else "DOES NOT WORK")
    return t


if __name__ == "__main__":
    print("halves meet at", cut.date())
    read("8 hours, every 4 hours (decides)", mu, y, 60)
    # information: the day's mean forecast, entered at its last moment and held five days (15 steps of 8 hours)
    full = y.reindex(pd.date_range(y.index[0], y.index[-1], freq="4h"))
    five = 100 * (np.exp(sum(np.log1p(full.shift(-2 * k) / 100) for k in range(15))) - 1)
    last = pd.Series(y.index, y.index).groupby(y.index.normalize()).max()
    day = {s: m.groupby(m.index.normalize()).mean().set_axis(last.to_numpy()) for s, m in mu.items()}
    read("the day's mean forecast, five days (information)", day, five.reindex(last.to_numpy()), 10)
