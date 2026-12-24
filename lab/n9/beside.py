"""Round N9BESIDE (docs/audit/2026-12-24-n9beside/PREREGISTERED.md): the 3-day market timer of N9 beside the daily book.
``python lab/n9/beside.py ROOT SIGNAL.csv LONGTRAIN_RUNS MASTER_RUNS MARKETTIME_RUNS``"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_overlay as O  # noqa: E402
import xs_time_read as T  # noqa: E402

SIZE, SPAN = 0.5, slice("2023-01-11", "2026-06-13")
HALVES = {"2023-24": slice("2023-01-11", "2024-12-31"), "2025-26": slice("2025-01-01", "2026-06-13")}


def exposure(raw: pd.Series, days: pd.DatetimeIndex) -> pd.Series:
    """What is held from the 04:00 trade of a day: the mean of the decisions of the 72 hours up to its midnight."""
    grid = raw.reindex(pd.date_range(raw.index[0], raw.index[-1], freq="4h")).ffill(limit=6).fillna(0.0)
    return grid.rolling(18, min_periods=18).mean().reindex(days).fillna(0.0)


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    days = uni.index
    held = uni.div(uni.sum(axis=1), axis=0).fillna(0.0)
    old = m["c"].notna().cumsum().where(uni).rank(axis=1, ascending=False, method="first") <= 100
    old = old.div(old.sum(axis=1), axis=0).fillna(0.0)
    btc = pd.DataFrame(0.0, days, uni.columns)
    btc["BTCUSDT"] = 1.0
    raw = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True)
    one = {c: exposure(raw[c], days) for c in raw}
    timer = {a: (one[f"{a}_s2"] + one[f"{a}_s3"]) / 2 for a in ("m18", "m2")}
    u, runs = uni.to_numpy(), Path(sys.argv[5])

    def model(s: int):
        def level(q, k: np.ndarray) -> np.ndarray:
            z = np.load(runs / f"own_s{s}" / f"{q}.npz")
            te = (days >= q.start_time) & (days <= q.end_time)
            with np.errstate(all="ignore"):
                return np.nanmean(np.where(u[k], z["te"] if k[te].any() else z["va"], np.nan), axis=1)
        return level

    before = O.overlay(sum(T.exposure(model(s), days) for s in T.SEEDS) / len(T.SEEDS), held)
    books = {"OURS6": E.mean_rank(E.seeds(Path(sys.argv[3]), uni, "direct158mse", (0, 1, 2, 3, 4, 5))),
             "MASTER": E.mean_rank(E.seeds(Path(sys.argv[4]), uni))}

    def net(w: pd.DataFrame, cost: float = B.COST) -> pd.Series:
        return (B.pnl(w, m, cost)["net"] * 100).loc[SPAN]

    def show(name: str, x: pd.Series, base: pd.Series) -> None:
        v = E.line(x / 100)
        print(f"  {name:28s} {x.mean():+.4f}  Sharpe {v['sr_year']:.2f}  max DD {v['maxdd']:.1f}  rise "
              f"{O.sharpe(x.to_numpy()) - O.sharpe(base.to_numpy()):+.3f}",
              x.groupby(x.index.year).mean().round(3).to_dict())

    e = timer["m18"]
    print(f"{SPAN.start} .. {SPAN.stop}; exposure of the timer: mean {e.loc[SPAN].mean():.3f}, largest "
          f"{e.loc[SPAN].max():.2f}; at size {SIZE} it adds {SIZE * e.loc[SPAN].mean():.1%} of capital on the mean")
    alone = net(held.mul(e, axis=0))
    show("the timer alone, size 1", alone, alone)
    seen = {}
    for b, sig in books.items():
        w = B.weights(sig, m, uni)
        base = net(w)
        add = held.mul(e * SIZE, axis=0)
        x = net(w + add)
        rise = {k: float(O.sharpe(x.loc[s].to_numpy()) - O.sharpe(base.loc[s].to_numpy()))
                for k, s in {"all": SPAN, **HALVES}.items()}
        lo, hi = O.rise_ci(x.to_numpy(), base.to_numpy())
        dd = E.line(x / 100)["maxdd"] - E.line(base / 100)["maxdd"]
        print(f"\n=== {b}; its daily return and the timer's correlate {base.corr(alone):+.2f}")
        show("daily alone", base, base)
        show(f"with the timer, size {SIZE}", x, base)
        print(f"    rise {rise['all']:+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]  {({k: round(rise[k], 3) for k in HALVES})}  "
              f"drawdown {dd:+.1f} points")
        v, blind = e.loc[SPAN].to_numpy(), []
        for k in np.random.default_rng(0).integers(30, len(v) - 30, T.DRAWS):
            f = pd.Series(0.0, days)
            f.loc[SPAN] = np.roll(v, k)
            blind.append(O.sharpe(net(w + held.mul(f * SIZE, axis=0)).to_numpy()) - O.sharpe(base.to_numpy()))
        beats = float((rise["all"] > np.array(blind)).mean())
        print(f"    beats {beats:.0%} of the moved copies (their mean {np.mean(blind):+.3f})")
        seen[b] = {"rise": rise, "lo": lo, "dd": dd, "beats": beats}
        show("same mean held flat", net(w + held * float(e.loc[SPAN].mean()) * SIZE), base)
        for s in (2, 3):
            show(f"seed {s} alone", net(w + held.mul(one[f"m18_s{s}"] * SIZE, axis=0)), base)
        for size in (0.2, 1.0):
            show(f"size {size}", net(w + held.mul(e * size, axis=0)), base)
        show("on the 100 oldest coins", net(w + old.mul(e * SIZE, axis=0)), base)
        show("on BTC alone", net(w + btc.mul(e * SIZE, axis=0)), base)
        show("the 8-hour target (m2)", net(w + held.mul(timer["m2"] * SIZE, axis=0)), base)
        y = net(w + before)
        show("TRENDLS timer, 20 %", y, base)
        a, c = O.rise_ci(x.to_numpy(), y.to_numpy())
        print(f"    the N9 timer less the TRENDLS timer: Sharpe {O.sharpe(x.to_numpy()) - O.sharpe(y.to_numpy()):+.3f} "
              f"CI95 [{a:+.3f}, {c:+.3f}]")
        show("both timers", net(w + add + before), base)
        dear, plain = net(w + add, 0.0015), net(w, 0.0015)
        show("0.15 % a side, with it", dear, plain)
        show("0.15 % a side, daily alone", plain, plain)
    a, r = seen["OURS6"], seen["OURS6"]["rise"]
    worth = (r["all"] >= 0.05 and min(r[k] for k in HALVES) > 0 and a["dd"] <= 1 and a["beats"] >= 0.9
             and seen["MASTER"]["rise"]["all"] > 0)
    print("\nVERDICT:", ("PROVEN ON THESE DAYS" if a["lo"] > 0 else "WORTH PAPER") if worth
          else "NOT WORTH IT" if r["all"] <= 0 or a["beats"] < 0.8 else "UNDECIDED")


if __name__ == "__main__":
    main()
