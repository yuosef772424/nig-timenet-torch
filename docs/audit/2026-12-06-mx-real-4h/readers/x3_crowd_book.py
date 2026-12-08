"""Round X3 (PREREGISTERED.md, "Round X3", owner 2026-12-08: "crowding can be a book of its own"): a model-free
contrarian book on the top traders' long / short ratio (TOP_LS), judged alone and as a second book beside E5.
Usage: x3_crowd_book.py EXT_DIR PANEL DAYS_Y365 NETTED_Y365
  EXT_DIR      fetch_vision.py's metrics_* files (the price: open-interest value / open interest, as screen_x1)
  PANEL        screen_x1.py's 4 h panel (TOP_LS, FUND), index (t, coin)
  DAYS_Y365    round 17i's day file of Y365 (logs_round17/days_y365.parquet), for E5's per-capital days
  NETTED_Y365  its netted text (E5's mean gross exposure, combo.py's per-capital divisor)
The book, per 4 h bar t of the fold TEST windows, coins with a signal and a price (>= 15 coins, else flat):
  long the K coins with the lowest signal, short the K with the highest, 0.5 / K each (gross 1, net 0); a held coin
  stays while its rank is within BUF of its end (turnover control). The signal is read LAG bars before t.
  P&L of bar t: w(t) . r(t -> t+1) - cost per side x sum |w(t) - w(t-1)|; a day is the sum of its bars.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from account import block_ci, drawdown
from combo import PARTS, exposures, report

FOLDS = [("2023-01-05 12:00", "2023-07-04 12:00"), ("2023-07-04 12:00", "2023-12-31 12:00"),
         ("2023-12-31 12:00", "2024-06-28 12:00"), ("2024-06-28 12:00", "2024-12-25 12:00"),
         ("2024-12-25 12:00", "2025-06-23 12:00"), ("2025-06-23 12:00", "2025-12-20 12:00"),
         ("2025-12-20 12:00", "2026-06-18 12:00")]           # screen_x1's, the same test windows as the model's
PRE = ("2022-01-02 00:00", "2023-01-05 12:00")                 # before any fold: the signal was not screened here
MAKER, TAKER = 0.0002, 0.0008                                  # per side (round trips 0.0004 / 0.0016)
N_PLACEBO = 50


def prices(ext: Path, coins, grid) -> pd.DataFrame:
    out = {}
    for c in coins:
        m = pd.read_parquet(ext / f"metrics_{c}.parquet", columns=["create_time", "sum_open_interest",
                                                                   "sum_open_interest_value"])
        m["t"] = pd.to_datetime(m["create_time"])
        m = m.drop_duplicates("t").set_index("t").sort_index()
        m = m[(m["sum_open_interest"] > 0) & (m["sum_open_interest_value"] > 0)]
        px = m["sum_open_interest_value"] / m["sum_open_interest"]
        out[c] = px.reindex(grid, method="ffill", tolerance=pd.Timedelta("30min"))
    return pd.DataFrame(out)


def weights(sig: np.ndarray, k: int, buf: int) -> np.ndarray:
    """Target weights per bar (rows) and coin (columns) from the signal; NaN = not tradable at that bar."""
    w = np.zeros_like(sig)
    held_l, held_s = set(), set()
    for i in range(len(sig)):
        ok = np.flatnonzero(np.isfinite(sig[i]))
        if len(ok) < 15:
            held_l, held_s = set(), set()
            continue
        order = ok[np.argsort(sig[i, ok], kind="stable")]       # ascending: the least crowded long first
        low, high = list(order), list(order[::-1])
        keep_l = held_l & set(low[:buf])
        keep_s = held_s & set(high[:buf])
        longs = list(keep_l) + [c for c in low if c not in keep_l and c not in keep_s][:k - len(keep_l)]
        shorts = list(keep_s) + [c for c in high if c not in keep_s and c not in longs][:k - len(keep_s)]
        w[i, longs], w[i, shorts] = 0.5 / k, -0.5 / k
        held_l, held_s = set(longs), set(shorts)
    return w


def book(sig: pd.DataFrame, ret: pd.DataFrame, window, k=3, buf=6, lag=1, cost=MAKER, leg=None):
    """Day P&L series (per capital) over one window, and the mean daily turnover."""
    s = sig.shift(lag)
    rows = (s.index >= window[0]) & (s.index < window[1])
    w = weights(s.to_numpy()[rows], k, buf)
    r = np.nan_to_num(ret.to_numpy()[rows])
    trade = np.abs(np.diff(np.vstack([np.zeros(w.shape[1]), w]), axis=0)).sum(1)
    if leg == "long":
        gross = (np.where(w > 0, w, 0) * r).sum(1)
    elif leg == "short":
        gross = (np.where(w < 0, w, 0) * r).sum(1)
    else:
        gross = (w * r).sum(1)
    bar = pd.Series(gross - cost * trade, index=s.index[rows])
    day = bar.groupby(bar.index.floor("D")).sum()
    return day, float(pd.Series(trade, index=s.index[rows]).groupby(s.index[rows].floor("D")).sum().mean())


def run(name, sig, ret, show=True, **kw):
    per, turn = zip(*(book(sig, ret, f, **kw) for f in FOLDS), strict=True)
    if show:
        report(name, list(per))
        print(f"  {'':14s} turnover {np.mean(turn):.2f} of capital a day", flush=True)
    return list(per)


def calmar(series) -> float:
    v = pd.concat(series).to_numpy()
    dd = drawdown(v)
    return v.mean() * 365 / dd if dd > 0 else np.inf


def main(ext, panel_path, days_path, netted_path):
    panel = pd.read_parquet(panel_path, columns=["TOP_LS", "FUND"])
    top = panel["TOP_LS"].unstack("coin")
    fund = panel["FUND"].unstack("coin")
    px = prices(Path(ext), top.columns, top.index)
    ret = (px.shift(-1) / px - 1).where(lambda x: x.abs() < 0.5)    # bar t -> t+1; a broken print is dropped
    top, fund = top.where(px.notna()), fund.where(px.notna())
    print(f"coins {top.shape[1]}, bars {top.shape[0]}; TOP_LS known on {top.notna().mean().mean():.0%} of cells")
    print("== X3 (the pre-registered book): TOP_LS, K 3, buffer 6, lag 1 bar, maker 0.0002 per side")
    x3 = run("X3", top, ret)
    run("X3 taker", top, ret, cost=TAKER)
    print("== X3's legs (contributions to X3, not hedged books)")
    run("long leg", top, ret, leg="long")
    run("short leg", top, ret, leg="short")
    print("== variants (printed, counted for nothing)")
    run("no buffer", top, ret, buf=3)
    run("K 1 buf 2", top, ret, k=1, buf=2)
    run("K 5 buf 10", top, ret, k=5, buf=10)
    run("lag 0", top, ret, lag=0)
    run("lag 6 (1 day)", top, ret, lag=6)
    run("FUND", fund, ret)
    both = (top.rank(axis=1, pct=True) + fund.rank(axis=1, pct=True)) / 2
    run("TOP_LS+FUND", both, ret)
    pre, _ = book(top, ret, PRE)
    lo, hi = block_ci([pre])
    print(f"  X3 in 2022 (before the folds, not screened): day {pre.mean() * 100:+.3f}% "
          f"[block90 {lo * 100:+.3f}, {hi * 100:+.3f}] Calmar {calmar([pre]):.2f}")
    print(f"== placebo: TOP_LS shuffled across coins within each bar, {N_PLACEBO} draws (same book)")
    rng = np.random.default_rng(0)
    pc = []
    vals = top.to_numpy()
    for _ in range(N_PLACEBO):
        sh = vals.copy()
        for i in range(len(sh)):
            ok = np.flatnonzero(np.isfinite(sh[i]))
            sh[i, ok] = rng.permutation(sh[i, ok])
        pc.append(calmar(run("", pd.DataFrame(sh, index=top.index, columns=top.columns), ret, show=False)))
    c3 = calmar(x3)
    print(f"  X3 Calmar {c3:.2f} above {np.mean(np.array(pc) < c3):.0%} of placebos (median {np.median(pc):.2f}, "
          f"p90 {np.quantile(pc, 0.9):.2f})")
    print("== beside E5 (Y365 four seeds, maker, netted and marked, per capital as combo.py)")
    d = pd.read_parquet(days_path)
    ex = exposures(netted_path)
    key = PARTS["E5"]
    e5 = d[d["key"] == key]
    e5 = (e5.groupby("day")["pnl"].sum() / ex[key.split("_mark")[0]])
    e5.index = pd.to_datetime(e5.index).tz_localize(None).normalize()
    a_s, b_s, m_s = [], [], []
    for f, x in zip(FOLDS, x3, strict=True):
        idx = e5[(e5.index >= pd.Timestamp(f[0]).normalize()) & (e5.index < pd.Timestamp(f[1]))].index.union(x.index)
        a, b = e5.reindex(idx, fill_value=0.0), x.reindex(idx, fill_value=0.0)
        a_s.append(a)
        b_s.append(b)
        m_s.append(0.5 * a + 0.5 * b)
    print(f"  day correlation E5 / X3 {pd.concat(a_s).corr(pd.concat(b_s)):+.3f}")
    report("E5", a_s)
    report("X3", b_s)
    report("50/50", m_s)


if __name__ == "__main__":
    main(*sys.argv[1:5])
