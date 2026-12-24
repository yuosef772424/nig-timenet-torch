"""TRENDLS (docs/audit/2026-12-24-trendls/PREREGISTERED.md): a market timer, long and short, beside the daily book.
``python lab/xs/xs_overlay.py ROOT MARKETTIME_RUNS LONGTRAIN_RUNS MASTER_RUNS``"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_time_read as T  # noqa: E402

SIZE, TRENDS, SPANS = 0.20, (20, 30, 60, 90), T.SPANS


def sharpe(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x.mean(axis=axis) / x.std(axis=axis) * 365 ** 0.5


def rise_ci(a: np.ndarray, b: np.ndarray, draws: int = 4000) -> tuple[float, float]:
    """CI95 of Sharpe(a) less Sharpe(b), the same days drawn for both, blocks of ten days."""
    rng, n = np.random.default_rng(0), len(a)
    idx = (rng.integers(0, n - 9, (draws, n // 10 + 1))[:, :, None] + np.arange(10)).reshape(draws, -1)[:, :n]
    return tuple(np.quantile(sharpe(a[idx]) - sharpe(b[idx]), [0.025, 0.975]))


def overlay(e: pd.Series, held: pd.DataFrame, size: float = SIZE) -> pd.DataFrame:
    """``size`` times the exposure less its usual level, 0.5; nothing before the first quarter."""
    return held.mul((e - 0.5).where(e.index >= SPANS["four years"].start, 0.0) * size, axis=0)


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    days, four = uni.index, SPANS["four years"]
    held = uni.div(uni.sum(axis=1), axis=0).fillna(0.0)
    btc = pd.DataFrame(0.0, days, uni.columns)
    btc["BTCUSDT"] = 1.0
    move = np.log(m["c"]).diff().where(uni).mean(axis=1)
    u, runs = uni.to_numpy(), Path(sys.argv[2])

    def model(s: int):
        def level(q, k: np.ndarray) -> np.ndarray:
            z = np.load(runs / f"own_s{s}" / f"{q}.npz")
            te = (days >= q.start_time) & (days <= q.end_time)
            with np.errstate(all="ignore"):
                return np.nanmean(np.where(u[k], z["te"] if k[te].any() else z["va"], np.nan), axis=1)
        return level

    def trend(n: int):
        v = move.rolling(n).sum().to_numpy()
        return lambda q, k: v[k]

    timers = {"MODEL": sum(T.exposure(model(s), days) for s in T.SEEDS) / len(T.SEEDS),
              "TREND": sum(T.exposure(trend(n), days) for n in TRENDS) / len(TRENDS)}
    books = {"OURS6": E.mean_rank(E.seeds(Path(sys.argv[3]), uni, "direct158mse", (0, 1, 2, 3, 4, 5))),
             "MASTER": E.mean_rank(E.seeds(Path(sys.argv[4]), uni))}
    print("the two exposures correlate", round(timers["MODEL"].loc[four].corr(timers["TREND"].loc[four]), 2),
          " mean", {k: round(float(e.loc[four].mean()), 2) for k, e in timers.items()})
    seen, nets = {}, {}

    def net(w: pd.DataFrame) -> pd.Series:
        return (B.pnl(w, m)["net"] * 100).loc[four].dropna()

    def show(name: str, x: pd.Series, base: pd.Series) -> None:
        v = E.line(x / 100)
        print(f"  {name:22s} {x.mean():+.4f}  Sharpe {v['sr_year']:.2f}  max DD {v['maxdd']:.1f}  rise "
              f"{sharpe(x.to_numpy()) - sharpe(base.to_numpy()):+.3f}",
              x.groupby(x.index.year).mean().round(3).to_dict())

    for b, sig in books.items():
        w = B.weights(sig, m, uni)
        base = net(w)
        print(f"\n=== {b}")
        show("daily alone", base, base)
        for t, e in timers.items():
            x = nets[b, t] = net(w + overlay(e, held))
            show(f"{t} 20 %", x, base)
            rise = {k: float(sharpe(x.loc[s].to_numpy()) - sharpe(base.loc[s].to_numpy())) for k, s in SPANS.items()}
            lo, hi = rise_ci(x.to_numpy(), base.to_numpy())
            dd = E.line(x / 100)["maxdd"] - E.line(base / 100)["maxdd"]
            seen[b, t] = {"rise": rise, "lo": lo, "dd": dd, "beats": np.nan}
            print(f"    rise {rise['four years']:+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]  2022-24 {rise['2022-24']:+.3f}  "
                  f"2024-26 {rise['2024-26']:+.3f}  drawdown {dd:+.1f} points")
            if b == "OURS6":
                v, blind = e.loc[four].to_numpy(), []
                for k in np.random.default_rng(0).integers(30, len(v) - 30, T.DRAWS):
                    f = pd.Series(0.5, days)
                    f.loc[four] = np.roll(v, k)
                    blind.append(sharpe(net(w + overlay(f, held)).to_numpy()) - sharpe(base.to_numpy()))
                seen[b, t]["beats"] = float((rise["four years"] > np.array(blind)).mean())
                print(f"    beats {seen[b, t]['beats']:.0%} of the moved copies (their mean {np.mean(blind):+.3f})")
            show(f"{t} 20 % on BTC", net(w + overlay(e, btc)), base)
            for size in (0.1, 0.3):
                show(f"{t} {size:.0%}", net(w + overlay(e, held, size)), base)
    said = {}
    for t in timers:
        a, b = seen["OURS6", t], seen["MASTER", t]
        r = a["rise"]
        worth = (r["four years"] >= 0.05 and min(r["2022-24"], r["2024-26"]) > 0 and a["dd"] <= 1 and a["beats"] >= 0.9
                 and b["rise"]["four years"] > 0)
        said[t] = (("PROVEN ON THESE DAYS" if a["lo"] > 0 else "WORTH PAPER") if worth
                   else "NOT WORTH IT" if r["four years"] <= 0 or a["beats"] < 0.8 else "UNDECIDED")
        print(f"\nVERDICT {t}: {said[t]}")
    x, y = (nets["OURS6", t].to_numpy() for t in timers)
    lo, hi = rise_ci(x, y)
    print(f"MODEL less TREND, Sharpe {sharpe(x) - sharpe(y):+.3f} CI95 [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
