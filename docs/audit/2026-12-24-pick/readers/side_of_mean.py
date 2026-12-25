"""Buys only of coins above their mean of 200 candles of 4 h, sells only of coins below it (owner 2026-12-25, an experiment and no rule).
``python side_of_mean.py ROOT MASTER.npz RISK.pkl PANEL.parquet IR.parquet MANY_DIR PICKS.parquet``: the files of ``records.py``, and the picks of
``hold_losers.py`` for PANEL's own rule.

Written before the first run (buys), and before any result was read (sells and both, which the owner added while it ran). WITH the mean: a buy whose
coin closed above the mean of its last 200 closes, a sell whose coin closed below it; the last 4 h candle known at the decision (00:00 UTC; for PANEL's
own rule the candle that ends at the entry). A coin with fewer than 200 candles is on neither side.
  PLAIN   the app's choice (``sizing.choose``): the strongest (buys) or weakest (sells) 5, 10 or 20 %, or both; a fifth of the capital a day
  FILTER  the same trades and amounts, but one that is not WITH the mean is ignored and its money stays idle
  AMONG   the 5, 10 or 20 % taken only among the coins on the right side, a fifth of the capital a day (one side alone)
  LEFT    the trades FILTER ignores
  NOMODEL every coin on the right side, a fifth of the capital a day: what the filter earns without a model
In at 04:00 UTC, out after five days or at 3 ATR; cost and funding paid; fixed size.
For each side, FILTER or AMONG counts as better only if, for MASTER and for MANY and at 5 % and at 10 %, a trade earns more AND the profit a year for
each point of the largest fall is higher, AND the 90 % interval of the gain a trade (days drawn in blocks of 20) is above zero in at least one of the
two models. FILTER04 repeats FILTER with the candle that ends at the entry; it only shows whether the four hours matter.
Expected: fewer trades and a smaller fall because less is held against the market, and little gain a trade: the models buy after falls."""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import hold_losers as H
import hold_trend as T
import records as R

G: dict = {}


def side_of(coins: list[str], days: pd.DatetimeIndex, hour: int) -> np.ndarray:
    """1 above the mean, -1 below, 0 unknown."""
    out = {}
    for c in coins:
        f = H.ROOT / "raw4h" / f"{c}.parquet"
        if f.exists():
            r = pd.read_parquet(f, columns=["t", "c"]).drop_duplicates("t").sort_values("t")
            x = pd.Series(r["c"].to_numpy(float), pd.to_datetime(r["t"].astype("int64"), unit="ms") + H.STEP)
            out[c] = np.sign(x - x.rolling(200).mean()).reindex(days + pd.Timedelta(hours=hour))
    return pd.DataFrame(out).reindex(columns=coins).fillna(0).to_numpy()


def line(name: str, w: np.ndarray, plain: tuple | None = None) -> tuple:
    """w: days x coins, the signed share of the day's fifth in each trade."""
    days = G["days"]
    g = np.where(w > 0, G["gain"][0], G["gain"][1])
    w = np.where(np.isfinite(g), np.abs(w), 0)
    g, on = np.nan_to_num(g), w > 0
    pay, s, n = (w * g).sum(1) / 5, (g * on).sum(1), on.sum(1)
    book = 1 + pay.cumsum()
    fall = (1 - book / np.maximum.accumulate(np.r_[1, book])[1:]).max()
    year, by = 100 * pay.sum() * 365.25 / len(pay), pd.Series(pay, days).groupby(days.year).sum()
    more = ""
    if plain is not None:
        at = np.random.default_rng(0).integers(0, len(days) - 20, (2000, len(days) // 20 + 1, 1)) + np.arange(20)
        at = at.reshape(2000, -1)
        d = s[at].sum(1) / n[at].sum(1) - plain[0][at].sum(1) / plain[1][at].sum(1)
        lo, hi = 100 * np.quantile(d, (.05, .95))
        more = f" | less PLAIN {100 * (s.sum() / n.sum() - plain[0].sum() / plain[1].sum()):+.2f} [{lo:+.2f}, {hi:+.2f}]"
    text = (f"{name:26s} {n.mean():5.1f} a day | size {100 * w.sum(1).mean():3.0f} % | net {100 * s.sum() / n.sum():+.2f} % a trade, won "
            f"{100 * (g[on] > 0).mean():.0f} % | {year:+4.0f} % a year, fall {100 * fall:3.0f} %, ratio {year / max(100 * fall, .1):+.2f} | by year "
            f"{' '.join(f'{100 * v:+4.0f}' for v in by)}{more}")
    return s, n, text


def chosen(model: str, side: str, share: int, right: bool) -> np.ndarray:
    w = np.zeros(G["up"].shape)
    for i, (rows, _) in enumerate(R.DAYS):
        if right:
            q = 1 if side == "buy" else -1
            rows = [r for r in rows if G["up"][i, G["where"][r["coin"]]] == q]
        for r in R.choose(rows, model, side, share) if rows else ():
            w[i, G["where"][r["coin"]]] = r["weight"]
    return w


def one(job: tuple) -> str:
    model, side, share = job
    w, name = chosen(model, side, share, False), f"{model} {side} {share} %"
    a = line(f"{name} PLAIN", w)
    fit, fit4 = (np.sign(w) == G[k] for k in ("up", "up4"))
    got = [a, line(f"{name} FILTER", w * fit, a), line(f"{name} FILTER04", w * fit4, a)]
    if side != "both":
        got.append(line(f"{name} AMONG", chosen(model, side, share, True), a))
    return "\n".join(v[2] for v in (*got, line(f"{name} LEFT", w * ~fit, a)))


def panel(s: int) -> str:
    f = G["picks"]
    coins, grid = sorted(f["coin"].unique()), pd.date_range(f["time"].min(), f["time"].max() + 2 * H.STEP, freq=H.STEP)
    px, live, fund = H.market(coins, grid)
    sma, out = T.trends(coins, grid)["SMA"], []
    pick = f[f["seed"] == s].pivot(index="time", columns="coin", values="pick").reindex(index=grid, columns=coins).eq(True).to_numpy()
    for name, q in (("PLAIN", pick), ("FILTER", pick & sma), ("LEFT", pick & ~sma)):
        eq, g, d = T.run(q, px, live, fund, None, "RULE")
        z = pd.Series(eq, grid).groupby(grid.year).last()
        fall, year = 100 * (1 - eq / np.maximum.accumulate(eq)).max(), 100 * (eq[-1] ** (2190 / len(eq)) - 1)
        out.append(f"seed {s} {name:7s} {len(d):6d} trades | net {100 * d['ret'].mean():+.2f} % a trade, won {100 * (d['ret'] > 0).mean():.0f} % | "
                   f"{year:+5.1f} % a year, fall {fall:4.1f} %, ratio {year / fall:+.2f} | held {100 * g.mean():.1f} % | by year "
                   f"{' '.join(f'{100 * v:+.0f}' for v in z / z.shift(fill_value=1.0) - 1)}")
    return "\n".join(out)


def main() -> None:
    _, uni, _, span = R.load()
    days, names = uni.index[span], list(uni.columns)
    where = {c: j for j, c in enumerate(names)}
    gain, ok = np.full((2, len(days), len(names)), np.nan), np.zeros((len(days), len(names)), bool)
    for i, (rows, g) in enumerate(R.DAYS):
        for r in rows:
            j = where[r["coin"]]
            gain[:, i, j], ok[i, j] = g[r["coin"]], True
    G.update(days=days, where=where, gain=gain, up=side_of(names, days, 0), up4=side_of(names, days, 4), picks=pd.read_parquet(sys.argv[7]))
    print("above the mean, % of the coins by year: "
          + " ".join(f"{y} {100 * (G['up'] > 0)[days.year == y][ok[days.year == y]].mean():.0f}" for y in sorted(set(days.year))))
    for q, side in ((1, "buy"), (-1, "sell")):
        w, n = (q * b / np.maximum(b.sum(1, keepdims=True), 1) for b in (ok, ok & (G["up"] == q)))
        a = line(f"every coin {side}", w)
        print(a[2] + "\n" + line(f"NOMODEL {side}", n, a)[2])
    with Pool(4) as p:
        rule = p.map_async(panel, (0, 1))
        for v in p.imap(one, [(n, s, k) for s in ("buy", "sell", "both") for n in R.DAILY for k in (5, 10, 20)]):
            print("\n" + v, flush=True)
        print("\nPANEL's own rule (every 4 h, 8 h, no target), an account\n" + "\n".join(rule.get()))


if __name__ == "__main__":
    main()
