"""Fetch per-coin derivatives data that is not derived from the coin's own candles (owner 2026-12-08): funding rate
(monthly files, 2020-01 on) and the 5-minute metrics (open interest, top-trader and global long/short ratios, taker
buy/sell volume ratio; daily files, about 2021-12 on) from data.binance.vision, USD-M futures.

Usage: python fetch_vision.py OUT_DIR [COIN ...]   (default: the 23 coins of the y365_23 artifact)
Writes OUT_DIR/{funding,metrics}_<COIN>.parquet. Missing files (before a coin's listing) are skipped; reruns skip
coins already written.
"""
import concurrent.futures as cf
import datetime as dt
import io
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://data.binance.vision/data/futures/um"
COINS23 = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT", "AVAXUSDT", "DOTUSDT", "DOGEUSDT",
           "TRXUSDT", "LINKUSDT", "LTCUSDT", "ATOMUSDT", "UNIUSDT", "ICPUSDT", "ETCUSDT", "FILUSDT", "APTUSDT",
           "XLMUSDT", "INJUSDT", "NEARUSDT", "XMRUSDT", "OPUSDT"]


def get_csv(url: str) -> pd.DataFrame | None:
    for _attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                z = zipfile.ZipFile(io.BytesIO(r.read()))
            return pd.read_csv(z.open(z.namelist()[0]))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:   # noqa: BLE001 - network hiccup: retry
            pass
    raise RuntimeError(f"failed: {url}")


def months(start: dt.date, end: dt.date):
    d = start.replace(day=1)
    while d <= end:
        yield d
        d = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)


def fetch(coin: str, out: Path, today: dt.date) -> str:
    f_out, m_out = out / f"funding_{coin}.parquet", out / f"metrics_{coin}.parquet"
    if not f_out.exists():
        urls = [f"{BASE}/monthly/fundingRate/{coin}/{coin}-fundingRate-{d:%Y-%m}.zip"
                for d in months(dt.date(2020, 1, 1), today)]
        with cf.ThreadPoolExecutor(8) as ex:
            parts = [p for p in ex.map(get_csv, urls) if p is not None]
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(f_out)
    if not m_out.exists():
        days = [dt.date(2021, 11, 1) + dt.timedelta(days=i) for i in range((today - dt.date(2021, 11, 1)).days)]
        urls = [f"{BASE}/daily/metrics/{coin}/{coin}-metrics-{d:%Y-%m-%d}.zip" for d in days]
        with cf.ThreadPoolExecutor(16) as ex:
            parts = [p for p in ex.map(get_csv, urls) if p is not None]
        if parts:
            pd.concat(parts, ignore_index=True).to_parquet(m_out)
    return coin


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    coins = sys.argv[2:] or COINS23
    today = dt.date.today() - dt.timedelta(days=2)
    for c in coins:
        print(fetch(c, out, today), flush=True)
