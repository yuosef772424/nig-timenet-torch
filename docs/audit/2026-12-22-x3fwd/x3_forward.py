"""Round X3FWD (PREREGISTERED.md): the frozen crowding book X3 on 2026-06-24 .. 2026-12-21, read once.
Usage: x3_forward.py EXT_DIR   (fetch_vision.py's funding_* / metrics_* files; missing late days are fetched first)"""
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

AUDIT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(AUDIT / "2026-12-06-mx-real-4h/readers"), str(AUDIT / "2026-12-08-external-features")]
import fetch_vision as V  # noqa: E402
import screen_x1 as S  # noqa: E402
import x3_crowd_book as X3  # noqa: E402
from account import block_ci, drawdown  # noqa: E402

NEW = ("2026-06-24 00:00", "2026-12-22 00:00")
LAST = dt.date(2026, 12, 21)


def top_up(ext: Path, coin: str) -> str:
    """Add the days after the file's last one (metrics daily, funding monthly)."""
    p = ext / f"metrics_{coin}.parquet"
    m = pd.read_parquet(p)
    day = pd.to_datetime(m["create_time"]).max().date()
    days = [day + dt.timedelta(days=i) for i in range((LAST - day).days + 1)]
    urls = [f"{V.BASE}/daily/metrics/{coin}/{coin}-metrics-{d:%Y-%m-%d}.zip" for d in days]
    with ThreadPoolExecutor(8) as ex:
        new = [x for x in ex.map(V.get_csv, urls) if x is not None]
    pd.concat([m, *new], ignore_index=True).drop_duplicates("create_time").to_parquet(p)
    q = ext / f"funding_{coin}.parquet"
    f = pd.read_parquet(q)
    have = pd.to_datetime(f["calc_time"], unit="ms").max().date()
    urls = [f"{V.BASE}/monthly/fundingRate/{coin}/{coin}-fundingRate-{d:%Y-%m}.zip" for d in V.months(have, LAST)]
    new = [x for x in map(V.get_csv, urls) if x is not None]
    pd.concat([f, *new], ignore_index=True).drop_duplicates("calc_time").to_parquet(q)
    return f"{coin} +{len(days)} days"


def paid(ext: Path, coins, grid) -> pd.DataFrame:
    """Funding rate paid by a long held from bar t to t + 1: the payments in (t, t + 4 h]."""
    out = {}
    for c in coins:
        f = pd.read_parquet(ext / f"funding_{c}.parquet").drop_duplicates("calc_time")
        t = pd.to_datetime(f["calc_time"], unit="ms").dt.round("min")
        bar = (t - pd.Timedelta(minutes=1)).dt.floor("4h")
        out[c] = f["last_funding_rate"].astype(float).groupby(bar.to_numpy()).sum()
    rate = pd.DataFrame(out).reindex(index=grid, columns=list(coins))
    late = rate.index >= "2026-12-01"                              # not published yet: the mean of the 180 bars before
    rate[late] = rate[~late].fillna(0.0).iloc[-180:].mean().to_numpy()
    return rate


def line(name: str, days: list[pd.Series]) -> pd.Series:
    v = pd.concat(days)
    lo, hi = block_ci(days)
    dd = drawdown(v.to_numpy())
    print(f"  {name:22s} {v.mean() * 100:+.3f} % a day [{lo * 100:+.3f}, {hi * 100:+.3f}] | windows > 0 "
          f"{sum(d.mean() > 0 for d in days)}/{len(days)} | maxDD {dd * 100:.1f} % | "
          f"Calmar {v.mean() * 365 / dd:.4f} | {len(v)} days", flush=True)
    return v


def main(ext: Path) -> int:
    coins = sorted(p.stem.removeprefix("metrics_") for p in ext.glob("metrics_*.parquet"))
    with ThreadPoolExecutor(6) as ex:
        print(len(list(ex.map(lambda c: top_up(ext, c), coins))), "coins topped up to", LAST)
    grid = pd.date_range("2022-01-01", "2026-12-22", freq="4h")
    top = pd.DataFrame({c: S.coin_frame(ext, c, grid)["TOP_LS"] for c in coins})
    px = X3.prices(ext, coins, grid)
    ret = (px.shift(-1) / px - 1).where(lambda x: x.abs() < 0.5)
    top = top.where(px.notna())
    fund = paid(ext, coins, grid)
    net = ret - fund.fillna(0.0)
    print("== the old folds (gate)")
    old = [X3.book(top, ret, f)[0] for f in X3.FOLDS]
    v = line("(a) as judged", old)
    calmar = v.mean() * 365 / drawdown(v.to_numpy())
    if len(coins) != 23 or abs(v.mean() * 100 - 0.082) > 0.001 or abs(calmar - 1.0) > 0.01:
        print("GATE FAILS: the old numbers are not repeated; the new window is not read")
        return 1
    line("(b) with funding", [X3.book(top, net, f)[0] for f in X3.FOLDS])
    rows = slice(NEW[0], "2026-12-21 20:00")
    print(f"== the new window; signal known on {top.loc[rows].notna().mean().mean():.1%} of cells")
    line("(a) as judged", [X3.book(top, ret, NEW)[0]])
    b = line("(b) with funding", [X3.book(top, net, NEW)[0]])
    lo, _ = block_ci([b])
    print("VERDICT:", "CONFIRMED" if lo > 0 else "UNDECIDED" if b.mean() > 0 else "REFUTED")
    print("== printed, counted for nothing")
    line("(b) taker", [X3.book(top, net, NEW, cost=X3.TAKER)[0]])
    for leg in ("long", "short"):
        line(f"(b) {leg} leg", [X3.book(top, net, NEW, leg=leg)[0]])
    print("  by month %:", (b.groupby(b.index.to_period("M")).sum() * 100).round(2).to_dict())
    s = top.shift(1)
    k = (s.index >= NEW[0]) & (s.index < NEW[1])
    w = X3.weights(s.to_numpy()[k], 3, 6)
    coin = pd.Series((w * np.nan_to_num(net.to_numpy()[k])).sum(axis=0) * 100, coins).sort_values()
    print("  coins %:", coin.head(4).round(1).to_dict(), coin.tail(4).round(1).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
