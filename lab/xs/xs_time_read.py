"""The reading of Round MARKETTIME. ``python lab/xs/xs_time_read.py ROOT RUNS [--look]`` (scores of xs_time.py)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402
from xs_jump import SPANS  # noqa: E402

SEEDS, HOLD, DRAWS = (0, 1), 5, 200


def place(past: np.ndarray, now: np.ndarray) -> np.ndarray:
    """The share of the validation days (they end before the quarter) whose level is not above today's: 0 to 1."""
    past = np.sort(past[np.isfinite(past)])
    return np.where(np.isfinite(now), np.searchsorted(past, now, side="right") / max(len(past), 1), 0.0)


def exposure(level, index: pd.DatetimeIndex, quarters: list | None = None) -> pd.Series:
    """``level(q, mask)``: the forecast's level on the days of ``mask``. Each day's decision is held five days."""
    out = pd.Series(0.0, index)
    for q, _, va, te in R.folds(index):
        if quarters is None or str(q) in quarters:
            out[te] = place(level(q, va), level(q, te))
    return out.rolling(HOLD, min_periods=1).mean()


def interval(x: np.ndarray, conf: float) -> tuple[float, float]:
    rng, n = np.random.default_rng(0), len(x)
    idx = (rng.integers(0, n - 9, (4000, n // 10 + 1))[:, :, None] + np.arange(10)).reshape(4000, -1)[:, :n]
    return tuple(np.quantile(x[idx].mean(axis=1), [(1 - conf) / 2, (1 + conf) / 2]))


def main() -> None:
    root, runs = sys.argv[1], Path(sys.argv[2])
    m = X.load(root)
    uni = X.universe(m)
    y, u, days = X.label(m, uni), uni.to_numpy(), uni.index
    basket = uni.div(uni.sum(axis=1), axis=0).fillna(0.0)
    move = np.log(m["c"]).diff().where(uni).mean(axis=1)
    four = SPANS["four years"]
    quarters = None
    if "--look" in sys.argv:
        done = [{f.stem for f in (runs / f"{a}_s{s}").glob("*.npz")} for a in ("own", "market") for s in SEEDS[:1]]
        quarters = sorted(set.intersection(*done))
        print("quarters read:", len(quarters))
        inside = days.to_period("Q").astype(str).isin(quarters)
        four = days[:-1][inside[:-1]]                              # the last day has no next price yet

    def level_of(arm: str, s: int):
        def level(q, mask: np.ndarray) -> np.ndarray:
            z = np.load(runs / f"{arm}_s{s}" / f"{q}.npz")
            te = (days >= q.start_time) & (days <= q.end_time)
            a = z["te"] if mask[te].any() else z["va"]
            with np.errstate(all="ignore"):
                return np.nanmean(np.where(u[mask], a, np.nan), axis=1)
        return level

    def net(e: pd.Series) -> pd.Series:
        return B.pnl(basket.mul(e, axis=0), m)["net"] * 100

    flat = net(pd.Series(1.0, days))
    trend, dip = move.rolling(20).sum().to_numpy(), -move.rolling(5).sum().to_numpy()
    seeds = SEEDS[:1] if quarters else SEEDS
    books = {a: [exposure(level_of(a, s), days, quarters) for s in seeds] for a in ("own", "market")}
    books = {"TREND": [exposure(lambda q, k: trend[k], days, quarters)],
             "DIP": [exposure(lambda q, k: dip[k], days, quarters)], **books}
    print(f"the basket always held: {flat.loc[four].mean():+.4f} a day")
    gain = {}
    for name, each in books.items():
        e = sum(each) / len(each)
        n = net(e)
        same = net(pd.Series(e.loc[four].mean(), days))
        d = (n - same).loc[four].dropna()
        lo, hi = interval(d.to_numpy(), 0.975)
        line = E.line(n.loc[four].dropna() / 100)
        v = e.loc[four].to_numpy()
        rng, blind = np.random.default_rng(0), []
        for k in rng.integers(30, max(31, len(v) - 30), DRAWS):
            f = pd.Series(0.0, days)
            f.loc[four] = np.roll(v, k)
            blind.append((net(f) - same).loc[four].mean())
        beats = float((d.mean() > np.array(blind)).mean())
        spans = {} if quarters else {k: d.loc[s].mean() for k, s in SPANS.items() if k != "four years"}
        gain[name] = (d.mean(), lo, hi, beats, min(spans.values(), default=np.nan))
        print(f"\n{name}: exposure {v.mean():.2f} (sd {v.std():.2f}); net {n.loc[four].mean():+.4f}, Sharpe "
              f"{line['sr_year']:.2f}, max DD {line['maxdd']:.1f}; the same exposure held flat "
              f"{same.loc[four].mean():+.4f}")
        print(f"  TIMING (less flat) {d.mean():+.4f} CI97.5 [{lo:+.4f}, {hi:+.4f}]",
              {k: round(float(x), 4) for k, x in spans.items()},
              f"beats {beats:.0%} of the moved copies")
        by = d.groupby(d.index.year).mean().round(3).to_dict()
        want = y.mean(axis=1)
        print("  timing by year", by, " exposure with the next 5 days",
              round(e.loc[four].corr(want.loc[four], method="spearman"), 3))
        if len(each) > 1:
            print("  each seed", [round(float((net(x) - net(pd.Series(x.loc[four].mean(), days))).loc[four].mean()), 4)
                                  for x in each], "their exposures correlate",
                  round(each[0].loc[four].corr(each[1].loc[four]), 2))
    if quarters:
        stop = all(gain[a][0] <= 0 for a in ("own", "market"))
        print("\nLOOK:", "STOP" if stop else "GO ON")
        return
    rule = max(gain["TREND"][0], gain["DIP"][0])
    arms = ("own", "market")
    good = [a for a in arms if gain[a][1] > 0 and gain[a][4] > 0 and gain[a][3] >= 0.95 and gain[a][0] > rule]
    bad = all(gain[a][0] <= 0 or gain[a][3] < 0.80 or gain[a][0] <= rule for a in arms)
    print("\nVERDICT:", f"IT TIMES THE MARKET ({', '.join(good)})" if good else "NO TIMING" if bad else "UNDECIDED")


if __name__ == "__main__":
    main()
