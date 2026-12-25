"""PANEL's own rule, but a trade is not closed while its coin is in an uptrend (owner 2026-12-25, information and no rule).
``python hold_trend.py ROOT PICKS.parquet OUT.csv``; the account, the prices and the picks of ``hold_losers.py``.

Written before the first run. An uptrend on the 4 h candles, known at the close: SMA (close above its mean of 200 candles), SUPER (Supertrend 10 / 3 up)
or EITHER. After its 8 h, and every 8 h from then on, a trade is judged; what is not kept is closed. No borrowed money.
  LOSER   a trade that gained is closed; a losing one is kept while its coin is in an uptrend
  LOSER+  the same, and a kept loser grows by its own loss when its coin is picked again (the owner's first idea)
  ALL     every trade, winning or losing, is kept while its coin is in an uptrend
Controls: RULE (closed after 8 h), and TREND, which holds every coin that is in the uptrend at ALL's average size and knows no model. Nine arms are tried
at once, so an arm counts as better only when it beats RULE in both seeds and in the fall as well, and ALL only when it beats TREND too."""
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import hold_losers as H

STEP, FEE, SLOTS = H.STEP, H.FEE, H.SLOTS


def trends(coins: list[str], grid: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    sma, sup = {}, {}
    for c in coins:
        r = pd.read_parquet(H.ROOT / "raw4h" / f"{c}.parquet", columns=["t", "h", "l", "c"]).drop_duplicates("t").sort_values("t")
        t = pd.to_datetime(r["t"].astype("int64"), unit="ms") + STEP
        h, lo, x = (r[k].to_numpy(float) for k in ("h", "l", "c"))
        sma[c] = pd.Series(x > pd.Series(x).rolling(200).mean().to_numpy(), t)
        prev = np.r_[x[0], x[:-1]]
        atr = pd.Series(np.maximum(h - lo, np.maximum(np.abs(h - prev), np.abs(lo - prev)))).ewm(alpha=0.1, adjust=False).mean().to_numpy()
        up, dn, state = (h + lo) / 2 + 3 * atr, (h + lo) / 2 - 3 * atr, np.zeros(len(x), bool)
        for i in range(1, len(x)):
            up[i] = up[i] if up[i] < up[i - 1] or x[i - 1] > up[i - 1] else up[i - 1]
            dn[i] = dn[i] if dn[i] > dn[i - 1] or x[i - 1] < dn[i - 1] else dn[i - 1]
            state[i] = x[i] >= dn[i] if state[i - 1] else x[i] > up[i]
        sup[c] = pd.Series(state, t)
    a, b = (pd.DataFrame(d).reindex(index=grid, columns=coins).eq(True).to_numpy() for d in (sma, sup))
    return {"SMA": a, "SUPER": b, "EITHER": a | b}


def run(pick, px, live, fund, keep, kind: str, size: float = 0.0):
    n, m = pick.shape
    dead = pd.DataFrame(~live[::-1]).rolling(18).min().to_numpy()[::-1] == 1
    qty, paid, cost, since = (np.zeros((2, m)) for _ in range(4))
    cash, eq, gross, done = 1.0, np.zeros(n), np.zeros(n), []
    for i in range(n):
        p, ok, b = np.nan_to_num(px[i]), live[i], i % 2
        if i:
            f = qty * np.nan_to_num(px[i - 1]) * fund[i]
            cash, cost = cash - f.sum(), cost + f
        e, q0 = cash + (qty * p).sum(), qty[b].copy()
        safe = np.where(p > 0, p, 1)
        if kind == "TREND":
            on = keep[i] & ok & ~dead[i]
            qty[b] = np.where(on & (q0 > 0), q0, np.where(on, size[i] * e / 2 / safe, 0))
            qty[b] = np.where(ok | dead[i], qty[b], q0)
        else:
            held, net = q0 > 0, qty[b] * p * (1 - FEE) - paid[b] - cost[b]
            stay = keep[i] if kind == "ALL" else keep[i] & (net < 0) if kind != "RULE" else np.zeros(m, bool)
            out = held & ((ok & ~stay) | dead[i])
            done += [(i, j, net[j] / paid[b, j], i - since[b, j]) for j in np.flatnonzero(out)]
            qty[b][out] = paid[b][out] = cost[b][out] = 0
            free = qty[b] == 0
            buy = np.where(pick[i] & ok & free, e / SLOTS, 0.0)
            if kind == "LOSER+":
                buy = np.where(pick[i] & ok & ~free, np.clip(-net, 0, paid[b]), buy)
            buy *= np.clip((e - (qty * p).sum()) / max(buy.sum(), 1e-12), 0, 1)
            since[b][free & (buy > 0)] = i
            qty[b] += buy / safe
            paid[b] += buy
            cost[b] += FEE * buy
        cash -= ((qty[b] - q0) * p).sum() + FEE * np.abs((qty[b] - q0) * p).sum()
        eq[i], gross[i] = cash + (qty * p).sum(), (qty * p).sum()
    return eq, gross / eq, pd.DataFrame(done, columns="i coin ret steps".split())


def seed(s: int, f: pd.DataFrame, coins, grid) -> tuple[dict, dict]:
    px, live, fund = H.market(coins, grid)
    pick = f[f["seed"] == s].pivot(index="time", columns="coin", values="pick").reindex(index=grid, columns=coins).eq(True).to_numpy()
    rows, days, t = {}, {}, trends(coins, grid)
    for arm in ["RULE"] + [f"{k} {q}" for k in ("LOSER", "LOSER+", "ALL", "TREND") for q in t]:
        kind, _, q = arm.partition(" ")
        size = 0.0
        if kind == "TREND":                                            # a fixed weight a coin, so that the average size is that of ALL
            size = np.full(len(grid), held[q] / max((t[q] & live).sum(1).mean(), 1e-9))
        eq, g, d = run(pick, px, live, fund, t.get(q), kind, size)
        if kind == "ALL":
            held = {**(held if q != "SMA" else {}), q: g.mean()}
        z = pd.Series(eq, grid)
        y, r = z.groupby(z.index.year).last(), z.groupby(z.index.floor("D")).last().pct_change().dropna()
        rows[arm] = {"a year %": 100 * (eq[-1] ** (2190 / len(eq)) - 1), "fall %": 100 * (1 - eq / np.maximum.accumulate(eq)).max(),
                     "sharpe": r.mean() / r.std() * 365 ** 0.5, **{str(k): 100 * v for k, v in (y / y.shift(fill_value=1.0) - 1).items()},
                     "trades": len(d), "won %": 100 * (d["ret"] > 0).mean(), "a trade %": 100 * d["ret"].mean(), "days": d["steps"].mean() / 6,
                     "held %": 100 * g.mean(), "held most %": 100 * g.max()}
        days[f"{arm} {s}"] = z.groupby(z.index.floor("D")).last()
    return rows, days


def main() -> None:
    f = pd.read_parquet(sys.argv[2])
    coins, grid = sorted(f["coin"].unique()), pd.date_range(f["time"].min(), f["time"].max() + 2 * STEP, freq=STEP)
    with ProcessPoolExecutor(2) as ex:
        got = list(ex.map(seed, (0, 1), [f] * 2, [coins] * 2, [grid] * 2))
    for s, (r, _) in enumerate(got):
        print(f"seed {s}\n" + pd.DataFrame(r).T.to_string(float_format=lambda v: f"{v:.2f}"))
    pd.DataFrame(got[0][1] | got[1][1]).to_csv(sys.argv[3], float_format="%.5f")


if __name__ == "__main__":
    main()
