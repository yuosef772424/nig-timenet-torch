"""The third paper book, PICK (docs/audit/2026-12-24-pick-paper/PREREGISTERED.md): the trades of the second book
(``xs_short.py``, which calls this file), each closed early at a profit target of 3 ATR. Beside it the same trades held
to the end (``short``) and the unfiltered ones (``plain``), all three with the same accounting. No money, no orders."""
from pathlib import Path

import numpy as np
import pandas as pd
import xs_book as B
import xs_data as X

TARGET, BARS, HOLD = 3.0, 30, X.HOLD
BOOKS = {"plain": ("plain", None), "short": ("short", None), "pick": ("short", TARGET)}


def atr(m: dict) -> pd.DataFrame:
    """Mean true range of the last 14 daily candles, known at the decision."""
    p = m["c"].shift()
    tr = np.fmax(np.fmax(m["h"] - m["l"], (m["h"] - p).abs()), (m["l"] - p).abs())
    return tr.rolling(14, min_periods=10).mean()


def entries(plain: pd.DataFrame, short: pd.DataFrame, m: dict, start: pd.Timestamp) -> pd.DataFrame:
    """The new trades of every day from ``start`` on: one fifth of the day's weights, signed."""
    a, out = atr(m).to_numpy(), []
    for name, w in (("plain", plain), ("short", short)):
        v = w.to_numpy()
        d, j = np.nonzero((v != 0) & np.asarray(w.index >= start)[:, None])
        out.append(pd.DataFrame({"day": w.index[d], "book": name, "coin": w.columns[j],
                                 "atr": [float(f"{x:.8g}") for x in a[d, j]], "w": (v[d, j] / HOLD).round(8)}))
    return pd.concat(out, ignore_index=True)


def day_returns(side, entry, high, low, marks, fund, level=None) -> tuple[np.ndarray, np.ndarray]:
    """Net return of each trade on each of its days (NaN: not known yet), and the candle of its exit (``BARS``: held).
    ``high``, ``low``: trades x 30 four-hour candles; ``marks``: the price at the end of each day. Half the cost at
    each end."""
    step, at, price = np.arange(HOLD), np.full(len(side), BARS), marks[:, -1]
    if level is not None:
        hit = np.where((side > 0)[:, None], high >= level[:, None], low <= level[:, None])
        at = np.where(hit.any(1), hit.argmax(1), BARS)
        price = np.where(at < BARS, level, price)
    last = np.minimum(at // 6, HOLD - 1)[:, None]
    p = np.where(step < last, marks, price[:, None])
    r = side[:, None] * (np.diff(np.c_[entry, p], axis=1) / entry[:, None] - np.where(step <= last, fund, 0.0))
    return r - B.COST * ((step == 0) + (step == last).astype(float)), at


def candles(root: Path, coins: list[str], t: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    got = {}
    for c in coins:
        d = pd.read_parquet(root / "raw4h" / f"{c}.parquet")
        d.index = pd.to_datetime(d["t"].astype("int64"), unit="ms")
        got[c] = d[d["qv"] > 0].reindex(t)
    return {k: pd.DataFrame({c: d[k] for c, d in got.items()}) for k in ("h", "l", "c")}


def results(e: pd.DataFrame, m: dict, root: Path, paid: pd.Period | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Day rows of the three books and one row per trade of ``pick``, from the RECORDED entries."""
    days = m["px"].index
    end = m["px"].notna().any(axis=1)[::-1].idxmax()               # the last day with a price traded
    coins = sorted(e["coin"].unique())
    first = e["day"].min()
    t = pd.date_range(first + X.LAG, end + X.LAG + (HOLD + 1) * X.DAY, freq="4h")
    c4 = {k: v.to_numpy() for k, v in candles(root, coins, t).items()}
    grid = pd.date_range(first, end + (HOLD + 1) * X.DAY, freq="D")
    px, f = (m[k].reindex(index=grid, columns=coins).to_numpy() for k in ("px", "fund"))
    known, rows, trades = len(days[(days >= first) & (days <= end)]) - 1, [], None
    for name, (src, target) in BOOKS.items():
        x = e[e["book"] == src]
        d, j = grid.get_indexer(x["day"]), np.array([coins.index(c) for c in x["coin"]], int)
        ok = (d < known) & np.isfinite(px[np.minimum(d, known), j]) & (x["w"] != 0).to_numpy()
        x, d, j = x[ok], d[ok], j[ok]
        q, entry = np.sign(x["w"].to_numpy()), px[d, j]
        path = {k: v[6 * d[:, None] + np.arange(BARS), j[:, None]] for k, v in c4.items()}
        to = d[:, None] + np.arange(1, HOLD + 1)
        seen = pd.DataFrame(np.c_[entry, path["c"]]).ffill(axis=1).to_numpy()[:, 6::6]
        marks = px[to, j[:, None]]
        marks = np.where(np.isfinite(marks), marks, seen)          # a coin that stopped trading: its last close
        marks = np.where(to <= known, marks, np.nan)
        level = None if target is None else entry + q * target * x["atr"].to_numpy()
        r, at = day_returns(q, entry, path["h"], path["l"], marks, np.nan_to_num(f[to - 1, j[:, None]]), level)
        size, live = np.abs(x["w"].to_numpy())[:, None], (to <= known)
        net = np.bincount((to - 1)[live], (size * r)[live], known)[:known]
        o = pd.DataFrame({"day": grid[:known], "book": name, "net": net})
        if paid is not None:
            o["final"] = [(v + X.DAY).to_period("M") <= paid for v in o["day"]]
        rows.append(o)
        if target is not None:
            trades = x[["day", "coin", "w"]].assign(entry=entry, target=level, hit=(at < BARS).astype(int),
                                                    whole=live.all(1), net=np.where(live, r, 0.0).sum(1))
    return pd.concat(rows, ignore_index=True), trades


def report(days: pd.DataFrame, trades: pd.DataFrame) -> None:
    n = days.pivot(index="day", columns="book", values="net") * 100
    for k in BOOKS:
        eq = (1 + n[k] / 100).cumprod()
        print(f"{k:6s} {len(n)} days, net {n[k].mean():+.3f} % a day, total {n[k].sum():+.2f} %, largest fall "
              f"{(1 - eq / eq.cummax().clip(lower=1)).max() * 100:.1f} %, worst day {n[k].min():+.2f} %")
    w = trades[trades["whole"]]
    d = n.sub(n["pick"], axis=0).mean() * -1
    print(f"pick less plain {d['plain']:+.4f}, less short {d['short']:+.4f} % a day; whole trades {len(w)}")
    if len(w):
        print(f"hit rate {100 * (w['net'] > 0).mean():.1f} %, net a trade {100 * w['net'].mean():+.3f} %, "
              f"target reached {100 * w['hit'].mean():.1f} %")
