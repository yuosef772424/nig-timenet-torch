"""The reading of Round N9 (docs/audit/2026-12-24-n9/PREREGISTERED.md).
``python read_n9.py CANDLES OLD_RUN_DIR NEW_RUNS SEEDS [--look]``: NEW_RUNS holds m2/ and m18/ of train_n9.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.eval.account import account_curve

COST, BOOKS, Q, STEP, DRAWS = 0.0008, 2, 0.90, pd.Timedelta("4h"), 200
HALVES = {"2023-24": slice("2023", "2024"), "2025-26": slice("2025", "2026")}


def breadth(val: pd.DataFrame, test: pd.DataFrame, top: bool = True) -> pd.Series:
    """The old rule: the share of the coins whose value is in the VAL tail (the best 10 %, or the worst)."""
    v = val["mu"].to_numpy(float)
    line = np.nanquantile(v, Q if top else 1 - Q)
    on = test["mu"] >= line if top else test["mu"] <= line
    return on.groupby(test["time"]).mean()


def held(e: pd.Series, bars: int) -> pd.Series:
    """A decision that is held ``bars`` bars, in sub-books of 8 hours: the mean of the last bars / 2 decisions of the
    same phase."""
    grid = e.reindex(pd.date_range(e.index[0], e.index[-1], freq=STEP)).ffill(limit=6).fillna(0.0)
    phase = np.arange(len(grid)) % BOOKS
    return grid.groupby(phase, group_keys=False).apply(lambda g: g.rolling(bars // 2, min_periods=1).mean()
                                                       ).sort_index().reindex(e.index)


def daily(e: pd.Series, basket: pd.DataFrame) -> pd.Series:
    eq = account_curve(e.reindex(basket.index).fillna(0.0).to_frame("basket"), basket, COST, BOOKS, STEP)
    d = eq.resample("D").last().ffill()
    return (d / d.shift(1).fillna(1.0) - 1) * 100


def blocks(n: int, draws: int = 4000) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.integers(0, n - 9, (draws, n // 10 + 1))[:, :, None] + np.arange(10)).reshape(draws, -1)[:, :n]


def sharpe(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=-1) / x.std(axis=-1) * 365 ** 0.5


def main() -> None:
    cc, old, new = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    seeds, look = [int(s) for s in sys.argv[4].split(",")], "--look" in sys.argv

    def r_table(s: int, k: int, part: str) -> pd.DataFrame:
        f = old / f"out_s{s}" / f"fold_{k:03d}_seed_{s}" / f"battery_table_{part}.parquet"
        t = pd.read_parquet(f, columns=["end_time", "coin", "mu", "y_ret"])
        return t.rename(columns={"end_time": "time"})

    def n_table(arm: str, s: int, k: int, part: str) -> pd.DataFrame:
        t = pd.read_parquet(new / arm / f"s{s}" / f"{k}_{part}.parquet")
        return t.assign(time=pd.to_datetime(t["timestamp"]).dt.tz_localize(None) + STEP, coin=t["asset"])

    old_t = {(s, k, p): r_table(s, k, p) for s in seeds for k in range(7) for p in ("val", "test")}
    rows = pd.concat([old_t[seeds[0], k, "test"] for k in range(7)])
    r = rows[np.isfinite(rows["y_ret"])].groupby("time")["y_ret"].mean().sort_index()
    basket = r.to_frame("basket")
    btc = rows[rows["coin"] == "BTCUSDT"].set_index("time")["y_ret"].sort_index().reindex(r.index).fillna(0.0)
    books = {"R (old target)": [held(pd.concat([breadth(old_t[s, k, "val"], old_t[s, k, "test"]) for k in range(7)]), 2)
                                for s in seeds]}
    for arm, bars in (("m2", 2), ("m18", 18)):
        books[arm] = [held(pd.concat([breadth(n_table(arm, s, k, "val"), n_table(arm, s, k, "test"))
                                      for k in range(7)]), bars) for s in seeds]
    names = sorted(set(rows["coin"]))
    close = pd.DataFrame({c: pd.read_parquet(cc / f"{c}_4h_hlcqv.parquet", columns=["close"])["close"] for c in names})
    close.index = close.index.tz_localize(None) + STEP
    for name, bars, top in (("DIP (1 day)", 6, False), ("TREND (20 days)", 120, True)):
        past = (close / close.shift(bars) - 1).rename_axis(index="time", columns="coin").stack().rename("move")
        parts = []
        for k in range(7):
            v, t = (old_t[seeds[0], k, p][["time", "coin"]].join(past, on=["time", "coin"])
                    .rename(columns={"move": "mu"}) for p in ("val", "test"))
            parts.append(breadth(v, t, top))
        books[name] = [held(pd.concat(parts), 2)]
    one = pd.Series(1.0, r.index)
    print(f"seeds {seeds}, {r.index[0]} .. {r.index[-1]}")
    for name, b in (("basket always held", basket), ("BTC always held", btc.to_frame("basket"))):
        x = daily(one, b)
        print(f"{name}: {x.mean():+.4f} a day, Sharpe {sharpe(x.to_numpy()):.2f}")
    got, day = {}, {}
    for name, each in books.items():
        e = sum(each) / len(each)
        x, flat = daily(e, basket), daily(one * e.mean(), basket)
        d, eq = x - flat, (1 + x / 100).cumprod()
        idx = blocks(len(d))
        lo, hi = np.quantile(d.to_numpy()[idx].mean(axis=1), [0.0125, 0.9875])
        v, blind = e.to_numpy(), []
        for k in np.random.default_rng(0).integers(180, len(v) - 180, DRAWS):
            blind.append((daily(pd.Series(np.roll(v, k), e.index), basket) - flat).mean())
        single = [float((daily(q, basket) - daily(one * q.mean(), basket)).mean()) for q in each]
        half = {k: float(d.loc[s].mean()) for k, s in HALVES.items()}
        got[name] = {"d": float(d.mean()), "lo": lo, "single": single, "half": half,
                     "beats": float((d.mean() > np.array(blind)).mean()), "sharpe": float(sharpe(x.to_numpy()))}
        day[name] = x
        print(f"\n{name}: exposure {e.mean():.3f}; {x.mean():+.4f} a day, Sharpe {got[name]['sharpe']:.2f}, max DD "
              f"{(1 - eq / eq.cummax()).max():.1%}, a year {eq.iloc[-1] ** (365 / len(eq)) - 1:+.1%}")
        print(f"  TIMING (less the same exposure held flat) {d.mean():+.4f} CI97.5 [{lo:+.4f}, {hi:+.4f}]; seeds "
              f"{[round(q, 4) for q in single]}; {({k: round(q, 4) for k, q in half.items()})}; beats "
              f"{got[name]['beats']:.0%} of the moved copies")
        ic = {int(y): round(float(g.corr(r.loc[g.index], method='spearman')), 3) for y, g in e.groupby(e.index.year)}
        print("  by year", d.groupby(d.index.year).mean().round(3).to_dict(), " rank correlation with the next 8 h", ic)
        s = np.sort(d.to_numpy())
        print(f"  without the best 10 days {s[:-10].mean():+.4f}")
    print()
    for arm in ("m2", "m18"):
        x, y = day[arm].to_numpy(), day["R (old target)"].to_numpy()
        idx = blocks(len(x))
        lo, hi = np.quantile(sharpe(x[idx]) - sharpe(y[idx]), [0.025, 0.975])
        g = got[arm]
        g["rise"], g["rise_lo"] = g["sharpe"] - got["R (old target)"]["sharpe"], lo
        print(f"{arm} less R: Sharpe {g['rise']:+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]")
    if look:
        print("LOOK:", {a: "GO ON" if got[a]["d"] > 0 else "STOP" for a in ("m2", "m18")})
        return
    simple = max(got[n]["sharpe"] for n in got if n.startswith(("DIP", "TREND")))
    for arm in ("m2", "m18"):
        g = got[arm]
        good = (g["lo"] > 0 and min(g["single"]) > 0 and min(g["half"].values()) > 0 and g["beats"] >= 0.95
                and g["sharpe"] > simple)
        bad = g["d"] <= 0 or g["beats"] < 0.80
        helps = "PROVEN BETTER" if g["rise_lo"] > 0 else "NOT BETTER" if g["rise"] <= 0 else "BETTER, NOT PROVEN"
        print(f"VERDICT {arm}: {'IT TIMES THE MARKET' if good else 'NO TIMING' if bad else 'UNDECIDED'}; "
              f"than the old target: {helps}")


if __name__ == "__main__":
    main()
