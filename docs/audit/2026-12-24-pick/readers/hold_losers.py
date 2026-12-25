"""PANEL's own rule when no losing trade is ever closed (owner 2026-12-25, information and no rule).
``python hold_losers.py ROOT PICKS.parquet OUT.csv``; PICKS: the recorded TEST rows of ``panel-rolling-001`` (time, coin, seed, pick), pick = forecast at or
above the line of ``panel_lines.json`` (solved from the recorded result of every fold, exact to 1e-12, and the recorded number of trades).

Written before the first run. Two sub-books (one a phase of the 8 h) with a slot a coin; a new trade costs equity / 202; 0.08 % of what is traded a side,
funding on the value held; prices are 4 h closes; the open losers count at the price of the moment in every number of the account.
  RULE    every trade is closed after 8 h (the tested rule)
  ASKED   after 8 h a trade is closed only if it gained after cost; a loser is left alone. When its coin is picked again the position grows by its own
          loss (down 50 %: half of what was paid is added) and is judged again 8 h later
  ANYTIME the same, but a forgotten position is also closed at the first look (every 8 h) at which it has gained
  NOADD   ASKED without the addition
  BASKET  no model: all coins held all the time at CASH's average size
Added after the first run, in which ASKED used up the account (each time a coin is picked again its whole loss is bought again, with borrowed money):
  CASH    ASKED, but it only buys with money the account has (no leverage); what is short is shared by the buys of the moment
          (ANYTIME and NOADD have this limit too)
  SLOT    ASKED with the other reading of "the size of the trade": a loss of 50 % adds half of one NORMAL trade, not half of the grown position
  SLOTCASH the same without borrowed money
A coin with no candle for three days or more is settled at its last price (delisted; LIT came back as another coin).
Expected: a very high share of winning trades and a deeper fall, because the open losers become a basket of falling coins."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT, FEE, STEP, SLOTS = Path(sys.argv[1]), 0.0008, pd.Timedelta("4h"), 202


def market(coins: list[str], grid: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Close, traded or not, and the funding a long pays in the 4 h that end at each time."""
    px, fund = {}, {}
    for c in coins:
        r = pd.read_parquet(ROOT / "raw4h" / f"{c}.parquet", columns=["t", "c"]).drop_duplicates("t")
        px[c] = pd.Series(r["c"].to_numpy(float), pd.to_datetime(r["t"].astype("int64"), unit="ms") + STEP)
        f = pd.read_parquet(ROOT / "fund" / f"{c}.parquet")
        t = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms").dt.round("h").dt.ceil("4h")
        fund[c] = f["last_funding_rate"].astype(float).groupby(t.to_numpy()).sum()
    p = pd.DataFrame(px).sort_index().reindex(columns=coins)
    seen = p.reindex(grid).notna().to_numpy()
    return p.ffill().reindex(grid, method="ffill").to_numpy(), seen, pd.DataFrame(fund).reindex(index=grid, columns=coins).fillna(0.0).to_numpy()


def run(pick, px, live, fund, kind: str, size: float = 0.0) -> tuple[np.ndarray, dict, pd.DataFrame]:
    n, m = pick.shape
    dead = pd.DataFrame(~live[::-1]).rolling(18).min().to_numpy()[::-1] == 1       # no candle now nor in the next three days
    qty, paid, active, since, adds = np.zeros((2, m)), np.zeros((2, m)), np.zeros((2, m), bool), np.zeros((2, m), int), np.zeros((2, m), int)
    cost = np.zeros((2, m))                                            # fees and funding of the open position so far
    cash, eq, gross, stuck, done = 1.0, np.zeros(n), np.zeros(n), np.zeros(n), []
    for i in range(n):
        p, ok = np.nan_to_num(px[i]), live[i]
        if i:
            f = qty * np.nan_to_num(px[i - 1]) * fund[i]
            cash, cost = cash - f.sum(), cost + f
        b, e = i % 2, cash + (qty * p).sum()
        q0, val = qty[b].copy(), qty[b] * p
        if kind == "BASKET":
            if i % 42 == 0:                                            # once a week back to the same size
                qty[b] = np.where(ok, size * e / 2 / max(ok.sum(), 1) / np.where(p > 0, p, 1), qty[b])
                k = 1 - b
                cash -= ((qty[b] - qty[k]) * p).sum() + FEE * np.abs((qty[b] - qty[k]) * p).sum()
                qty[k] = qty[b]
                cash -= ((qty[b] - q0) * p).sum() + FEE * np.abs((qty[b] - q0) * p).sum()
        else:
            held = q0 > 0
            net = val * (1 - FEE) - paid[b] - cost[b]
            judged = held & ok & (active[b] | (kind == "ANYTIME"))
            out = judged & ((net >= 0) | (kind == "RULE"))
            out |= held & ok & pick[i] & (net >= 0)                    # picked again when it has recovered: a new trade
            out |= held & dead[i]
            for j in np.flatnonzero(out):
                done.append((i, j, net[j] / paid[b, j], net[j] / e, i - since[b, j], adds[b, j]))
            qty[b][out] = paid[b][out] = cost[b][out] = 0
            adds[b][out] = 0
            new = pick[i] & ok & (qty[b] == 0)
            old = pick[i] & ok & (qty[b] > 0)
            buy = np.where(new, e / SLOTS, 0.0)
            if kind in ("ASKED", "CASH", "ANYTIME"):
                buy = np.where(old, np.minimum(-net / np.where(paid[b] > 0, paid[b], 1), 1.0) * paid[b], buy)
            if kind in ("SLOT", "SLOTCASH"):
                buy = np.where(old, np.minimum(-net / np.where(paid[b] > 0, paid[b], 1), 1.0) * e / SLOTS, buy)
            if kind in ("CASH", "ANYTIME", "NOADD", "SLOTCASH"):
                buy *= np.clip((e - (qty * p).sum()) / max(buy.sum(), 1e-12), 0, 1)
            new &= buy > 0
            since[b][new] = i
            adds[b][old] += 1
            qty[b] += buy / np.where(p > 0, p, 1)
            paid[b] += buy
            trade = np.abs((qty[b] - q0) * p)                          # closed and bought again at once: only the difference is traded
            cost[b] += FEE * buy
            cash -= ((qty[b] - q0) * p).sum() + FEE * trade.sum()
            active[b] = pick[i] & ok
        eq[i], gross[i], stuck[i] = cash + (qty * p).sum(), (qty * p).sum(), ((qty > 0) & ~active).sum()
        if eq[i] <= 0:
            eq[i:], gross[i:], qty[:] = 1e-9, 0.0, 0.0
            print(kind, "the account is gone on", i, "steps after the start; held a week before", round(gross[i - 42] / eq[i - 42], 2), "times the capital")
            break
    left = qty > 0
    share = (qty * np.nan_to_num(px[-1]) / np.where(paid > 0, paid, 1) - 1)[left]
    return eq, {"gross": gross / eq, "stuck": stuck, "open n": int(left.sum()), "open mean": share.mean() if left.any() else 0.0,
                "age": (n - since[left]).max() / 6 if left.any() else 0}, pd.DataFrame(done, columns="i coin ret gain steps adds".split())


def main() -> None:
    f = pd.read_parquet(sys.argv[2])
    coins = sorted(f["coin"].unique())
    grid = pd.date_range(f["time"].min(), f["time"].max() + 2 * STEP, freq=STEP)
    px, live, fund = market(coins, grid)
    jump = np.abs(np.diff(np.log(px), axis=0))
    print(f"{grid[0]} .. {grid[-1]}, {len(coins)} coins; coins with no price at the end {[c for c, k in zip(coins, live[-1], strict=True) if not k]}; "
          f"4 h moves over 60 %: {[(coins[j], str(grid[i + 1]), round(float(np.exp(np.log(px[i + 1, j] / px[i, j])) - 1), 2)) for i, j in np.argwhere(jump > 0.5)]}")
    rows, days = {}, {}
    for s in (0, 1):
        pick = f[f["seed"] == s].pivot(index="time", columns="coin", values="pick").reindex(index=grid, columns=coins).eq(True).to_numpy()
        size = 0.0
        for kind in ("RULE", "ASKED", "CASH", "SLOT", "SLOTCASH", "ANYTIME", "NOADD", "BASKET"):
            eq, o, d = run(pick, px, live, fund, kind, size)
            if kind == "CASH":
                size = float(o["gross"].mean())
            q = pd.Series(eq, grid)
            y = q.groupby(q.index.year).last()
            rows[f"{kind} {s}"] = {
                "a year %": 100 * (eq[-1] ** (365 * 6 / len(eq)) - 1), "fall %": 100 * (1 - eq / np.maximum.accumulate(eq)).max(),
                **{str(k): 100 * v for k, v in (y / y.shift(fill_value=1.0) - 1).items()}, "closed": len(d), "won %": 100 * (d["ret"] > 0).mean(),
                "a trade %": 100 * d["ret"].mean(), "held mean %": 100 * o["gross"].mean(), "held most %": 100 * o["gross"].max(),
                "open": o["open n"], "open mean %": 100 * o["open mean"], "oldest days": o["age"]}
            days[f"{kind} {s}"] = q.groupby(q.index.floor("D")).last()
            days[f"{kind} {s} held"] = pd.Series(o["gross"], grid).groupby(grid.floor("D")).last()
    print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.2f}"))
    pd.DataFrame(days).to_csv(sys.argv[3], float_format="%.5f")


if __name__ == "__main__":
    main()
