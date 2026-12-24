"""Round TAKEPROFIT (../PREREGISTERED.md). ``python take_profit.py ROOT SCORES.npz`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-24-when-fails/readers"]
import whenfails as W  # noqa: E402

B, X = W.B, W.X
LEVELS, BARS, FEE = (0.5, 1.0, 1.5, 2.0, 3.0), 30, W.FEE


def candles(root: str, index: pd.DatetimeIndex, coins: pd.Index) -> dict[str, np.ndarray]:
    """Four-hour open, high, low, close; row 6 d is the 04:00 candle of day d, the entry."""
    t = pd.date_range(index[0] + X.LAG, index[-1] + X.LAG, freq="4h")
    t = t[t < X.HOLDOUT]
    out = {k: np.full((len(t), len(coins)), np.nan) for k in "ohlc"}
    for j, c in enumerate(coins):
        d = pd.read_parquet(Path(root) / "raw4h" / f"{c}.parquet")
        d.index = pd.to_datetime(d["t"].astype("int64"), unit="ms")
        d = d[d["qv"] > 0].reindex(t)
        for k in out:
            out[k][:, j] = d[k].to_numpy()
    return out


def atr(m: dict) -> np.ndarray:
    p = m["c"].shift()
    tr = np.fmax(np.fmax(m["h"] - m["l"], (m["h"] - p).abs()), (m["l"] - p).abs())
    return tr.rolling(14, min_periods=10).mean().to_numpy()


def leave(path: dict, entry: np.ndarray, side: np.ndarray, dist: np.ndarray, last: np.ndarray, stop: bool):
    """Exit price and candle number (BARS: held to the end) of every trade. ``dist``: the distance in price."""
    up = (side > 0) != stop                                        # the level lies above the entry
    level = entry + np.where(up, dist, -dist)
    hit = np.where(up[:, None], path["h"] >= level[:, None], path["l"] <= level[:, None])
    at = np.where(hit.any(1), hit.argmax(1), BARS)
    price = np.where(at < BARS, level, last)
    if stop:
        o = path["o"][np.arange(len(at)), np.minimum(at, BARS - 1)]
        worse = np.where(side > 0, np.fmin(level, o), np.fmax(level, o))
        price = np.where(at < BARS, worse, last)
    return price, at


def net_of(side, entry, price, at, fund) -> np.ndarray:
    day = np.minimum(at // 6, X.HOLD - 1)
    return side * (price / entry - 1) - side * fund[np.arange(len(at)), day] - FEE


def ci(x: np.ndarray, p: float) -> tuple[float, float]:
    return tuple(np.quantile(x[W.boot(x, 10, 4000)].mean(1), [p / 2, 1 - p / 2]))


def main() -> None:
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    sig = W.load_scores(sys.argv[2], uni)[0]["MASTER"]
    rnd = pd.DataFrame(np.random.default_rng(0).random(uni.shape), uni.index, uni.columns).where(uni)
    c4, a = candles(sys.argv[1], uni.index, uni.columns), atr(m)
    px, f = m["px"].to_numpy(), m["fund"].to_numpy()
    four = (uni.index >= W.SPANS["four years"].start) & (uni.index <= X.HOLDOUT - pd.Timedelta(days=X.HOLD + 1))
    halves = {n: (uni.index >= W.SPANS[n].start) & (uni.index <= W.SPANS[n].stop) & four for n in ("2022-24", "2024-26")}
    print(f"{four.sum()} days of decisions; net after 0.16 % and funding, the market left in\n")
    for name, s in (("MASTER", sig), ("RANDOM", rnd)):
        raw = B.weights(s, m, uni, hold=1).to_numpy()
        r = s.where(uni).rank(axis=1, pct=True).to_numpy()
        for what, side in (("traded", np.sign(raw)), ("ALL", np.where(r > 0.5, 1.0, np.where(r <= 0.5, -1.0, 0.0)))):
            d, j = np.nonzero(side * four[:, None] * np.isfinite(px) * np.isfinite(a))
            q, e = side[d, j], px[d, j]
            rows = 6 * d[:, None] + np.arange(BARS)
            path = {k: v[rows, j[:, None]] for k, v in c4.items()}
            end = px[d + X.HOLD, j]                                 # a coin that stops trading ends at its last close
            seen = pd.DataFrame(path["c"]).ffill(axis=1).to_numpy()[:, -1]
            end = np.where(np.isfinite(end), end, np.where(np.isfinite(seen), seen, e))
            fund = np.cumsum(np.stack([f[d + i, j] for i in range(X.HOLD)], 1), 1)
            w = np.abs(raw[d, j]) / X.HOLD
            day = lambda v, k: np.bincount(d, v, len(four))[k]  # noqa: E731,B023
            base = net_of(q, e, end, np.full(len(d), BARS), fund)
            print(f"== {name}, {what}: {len(d)} trades")
            for kind in ("none", "target", "stop"):
                for k in (LEVELS if kind != "none" else (np.nan,)):
                    price, at = (end, np.full(len(d), BARS)) if kind == "none" else leave(
                        path, e, q, k * a[d, j], end, kind == "stop")
                    n = net_of(q, e, price, at, fund)
                    lo, hi = 0.0, 0.0
                    g = np.stack([day(n, four), day(None, four)], 1)
                    i = W.boot(g)
                    lo, hi = np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [0.025, 0.975]) * 100
                    o = np.sort(n)[:len(n) // 100]
                    t = (f"  {kind:6s} {'' if kind == 'none' else k:>4}  net a trade {100 * n.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  hit "
                         f"{100 * (n > 0).mean():4.1f} %  level reached {100 * (at < BARS).mean():4.1f} %  days held "
                         f"{np.minimum(at + 1, BARS).mean() / 6:.1f}  mean win {100 * n[n > 0].mean():+.2f} loss {100 * n[n <= 0].mean():+.2f}"
                         f"  worst 1 % {100 * o.mean():+.0f}  long {100 * n[q > 0].mean():+.3f} short {100 * n[q < 0].mean():+.3f}")
                    if what == "traded":
                        x = 100 * day(w * (n - base), four)
                        l99, h99 = ci(x, 0.01)
                        by = [100 * day(w * (n - base), h).mean() for h in halves.values()]
                        v = "HELPS" if l99 > 0 and min(by) > 0 else "HURTS" if h99 < 0 else "no difference shown"
                        t += f"\n         book {100 * day(w * n, four).mean():+.4f} % a day"
                        if kind != "none":
                            t += (f", less none {x.mean():+.4f} CI99 [{l99:+.4f}, {h99:+.4f}], halves {by[0]:+.4f} {by[1]:+.4f}"
                                  f" -> {v}")
                    print(t)
            print()


if __name__ == "__main__":
    main()
