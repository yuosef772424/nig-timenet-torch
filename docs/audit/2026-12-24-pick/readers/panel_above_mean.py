"""PANEL's own rule with buys only above the mean of 200 (``side_of_mean.py``): is the gain from a few days? Written after that result was seen, so it
can weaken it and not prove it. ``python panel_above_mean.py ROOT PICKS.parquet``. FILTER, LEFT, PLAIN as there. In RANDOM each signal keeps as many
coins as FILTER, drawn from its picks: what trading less does without the mean. Days are drawn in blocks of 20; 90 % intervals."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import hold_losers as H
import hold_trend as T


def seed(s: int) -> str:
    f = pd.read_parquet(sys.argv[2])
    coins, grid = sorted(f["coin"].unique()), pd.date_range(f["time"].min(), f["time"].max() + 2 * H.STEP, freq=H.STEP)
    px, live, fund = H.market(coins, grid)
    sma, rng = T.trends(coins, grid)["SMA"], np.random.default_rng(0)
    pick = f[f["seed"] == s].pivot(index="time", columns="coin", values="pick").reindex(index=grid, columns=coins).eq(True).to_numpy()
    keep = pick & sma
    lot = np.where(pick, rng.random((20, *pick.shape)), 9.).argsort(-1).argsort(-1) < keep.sum(1)[:, None]
    day = grid.floor("D")
    arms, daily, out = {"PLAIN": pick, "FILTER": keep, "LEFT": pick & ~sma}, {}, []

    def shape(eq: np.ndarray) -> tuple[float, float, float, pd.Series]:
        r = pd.Series(eq, grid).groupby(day).last().pct_change().dropna()
        year, fall = 100 * (eq[-1] ** (2190 / len(eq)) - 1), 100 * (1 - eq / np.maximum.accumulate(eq)).max()
        return year, fall, r.mean() / r.std() * 365 ** .5, r

    for n, q in arms.items():
        eq, _, d = T.run(q, px, live, fund, None, "RULE")
        year, fall, sharpe, r = shape(eq)
        t = pd.DataFrame({"day": day[d["i"].to_numpy(int)], "ret": d["ret"].to_numpy()})
        a = t.groupby("day")["ret"].agg(["sum", "size"]).reindex(r.index, fill_value=0)
        daily[n] = (a["sum"].to_numpy(), a["size"].to_numpy(), r.to_numpy())
        by, top = t.groupby(t["day"].dt.year)["ret"].mean() * 100, np.sort(r.to_numpy())[:-10]
        out.append(f"seed {s} {n:6s} | {year:+5.1f} % a year, fall {fall:4.1f} %, Sharpe {sharpe:.2f}, without its ten best days {top.mean() * 36500:+.1f} % a year | "
                   f"a trade by year {' '.join(f'{v:+.2f}' for v in by)}")
    ran = np.array([shape(T.run(q, px, live, fund, None, "RULE")[0])[:3] for q in lot])
    out.append(f"seed {s} RANDOM | {ran[:, 0].mean():+5.1f} % a year [{ran[:, 0].min():+.1f}, {ran[:, 0].max():+.1f}], fall {ran[:, 1].mean():4.1f} %, Sharpe {ran[:, 2].mean():.2f} "
               f"[{ran[:, 2].min():.2f}, {ran[:, 2].max():.2f}] of 20 draws")
    n = len(r)
    at = (rng.integers(0, n - 20, (2000, n // 20 + 1, 1)) + np.arange(20)).reshape(2000, -1)
    mean = {k: v[0][at].sum(1) / v[1][at].sum(1) for k, v in daily.items()}
    sh = {k: v[2][at].mean(1) / v[2][at].std(1) * 365 ** .5 for k, v in daily.items()}
    for name, x in (("a trade, FILTER less PLAIN", 100 * (mean["FILTER"] - mean["PLAIN"])), ("a trade, FILTER less LEFT", 100 * (mean["FILTER"] - mean["LEFT"])),
                    ("Sharpe, FILTER less PLAIN", sh["FILTER"] - sh["PLAIN"])):
        out.append(f"seed {s} {name}: {x.mean():+.2f} [{np.quantile(x, .05):+.2f}, {np.quantile(x, .95):+.2f}]")
    return "\n".join(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        print("\n".join(ex.map(seed, (0, 1))))
