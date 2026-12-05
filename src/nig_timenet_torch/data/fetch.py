"""Binance candle download

PURPOSE: Download raw candles (Binance USDT-perpetual API and the public data.binance.vision archive) into the
    layout the old project reads.
TAGS: fetch, binance, klines, csv layout, asset registry, resume
PITFALLS: network code, not exercised by CI (tests use a fake Http); a NEW file is written to <file>.tmp and replaced
    into place (a crash leaves no half file); appending on resume is not atomic: a corrupt last row of a resumed file
    must be removed by hand; vision lists the archive first, so a coin it does not list is skipped, not probed.

Download raw candles into the layout crypto-signal-prediction reads, with the same file and column names:

    <root>/<raw_dir>/<SYMBOL>.csv[.gz]       timestamp (ms), datetime_utc, open, high, low, close, volume,
                                             quote_volume, trades, taker_buy_volume, taker_buy_quote_volume
    <root>/crypto_data/asset_registry.csv    one row per coin (name, status, first/last candle, gaps, ...)

Two sources, the same two the reference tools use: the live USDT-perpetual futures API (fapi.binance.com
``/fapi/v1/klines``) and the public archive data.binance.vision (monthly zips, daily zips for the open month).
Both resume from the last row already in a file. The vision source lists the monthly zips that exist (S3 listing) and
asks for daily zips only after the last listed month. All network access goes through ``Http`` so tests inject a fake.
"""

import csv
import gzip
import io
import json
import os
import time
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from nig_timenet_torch.core.schema import OHLCV_COLUMNS, QUOTE_VOLUME_COL
from nig_timenet_torch.core.timeframe import tf_timedelta
from nig_timenet_torch.data.settings import SourceSettings

__all__ = ["CSV_HEADER", "Http", "VISION_MONTHLY", "archive_tag", "monthly_url", "daily_url", "unzip_first",
           "kline_row", "fmt_dt", "raw_path", "fetch_symbol", "fetch_all", "update_registry", "file_stats",
           "read_registry", "vision_klines", "recent_klines", "vision_months", "archive_symbols", "s3_list"]

CSV_HEADER = ["timestamp", "datetime_utc", *OHLCV_COLUMNS, QUOTE_VOLUME_COL, "trades",
              "taker_buy_volume", "taker_buy_quote_volume"]
FAPI = "https://fapi.binance.com"
VISION = "https://data.binance.vision"
#: the USD-M futures kline archive (monthly zips, daily zips for the open month): the ONE downloader in the package
#: (``data.vision_slice`` uses these helpers too; ``nig_backtest`` keeps its own copy on purpose)
VISION_MONTHLY = f"{VISION}/data/futures/um/monthly/klines"
VISION_DAILY = f"{VISION}/data/futures/um/daily/klines"
#: the S3 listing endpoint of the same bucket (which monthly zips exist)
VISION_LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
PAGE = 1500
REGISTRY_COLUMNS = ["name", "status", "onboard_date_utc", "first_candle_utc", "last_candle_utc", "interval",
                    "n_candles", "n_gaps", "missing_candles", "max_gap_hours", "zero_volume_candles",
                    "bad_ohlc_rows", "extended_columns", "file"]


class Http:
    """The two requests the downloaders make. `get_bytes` returns None for a missing (404) object."""

    def get_json(self, url: str, params: dict | None = None):
        import requests
        r = requests.get(url, params=params, timeout=25)
        r.raise_for_status()
        return r.json()

    def get_bytes(self, url: str) -> bytes | None:
        import requests
        r = requests.get(url, timeout=60)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content


def fmt_dt(ms: int) -> str:
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").strftime("%Y-%m-%d %H:%M:%S")


def kline_row(k: list) -> list:
    """Binance kline [openTime, o, h, l, c, v, closeTime, quoteVol, trades, takerBase, takerQuote, _] -> CSV row."""
    return [int(k[0]), fmt_dt(int(k[0])), k[1], k[2], k[3], k[4], k[5], k[7], k[8], k[9], k[10]]


def raw_path(s: SourceSettings, name: str) -> Path:
    return Path(s.root) / s.raw_dir / s.pattern.format(name=name, interval=s.interval)


def _open_text(path: Path, mode: str, gz: bool | None = None):
    if str(path).endswith(".gz") if gz is None else gz:
        return gzip.open(path, mode + "t", newline="", encoding="utf-8")
    return open(path, mode, newline="", encoding="utf-8")


def _last_ts(path: Path) -> int | None:
    if not path.exists():
        return None
    last = None
    with _open_text(path, "r") as f:
        for row in csv.reader(f):
            if row and row[0].isdigit():
                last = int(row[0])
    return last


def _append(path: Path, rows: list[list]) -> None:
    """Append to an existing file; a new file is written to ``<file>.tmp`` and replaced into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    target = path.with_name(path.name + ".tmp") if new else path
    gz = str(path).endswith(".gz")
    with _open_text(target, "a", gz) as f:
        w = csv.writer(f)
        if new:
            w.writerow(CSV_HEADER)
        w.writerows(rows)
    if new:
        os.replace(target, path)


def _ms(text: str) -> int:
    return int(pd.Timestamp(text, tz="UTC").timestamp() * 1000) if text else 0


FUTURES_KLINES = f"{FAPI}/fapi/v1/klines"


def _futures_rows(http: Http, symbol: str, interval: str, lo: int, hi: int, url: str = FUTURES_KLINES,
                  stop_on_short: bool = True) -> list[list]:
    """Pages of klines from ``lo`` up to (not including) ``hi``. A page shorter than the limit asked ends the loop
    (``stop_on_short``) unless the endpoint caps its pages below the limit (the spot mirror gives 1000, not 1500): then
    only an empty page or reaching ``hi`` ends it, so a capped page never cuts the newest bars off."""
    rows, cur = [], lo
    while cur < hi:
        params = {"symbol": symbol, "interval": interval, "startTime": cur, "limit": PAGE}
        if hi < 2 ** 62:
            params["endTime"] = hi - 1
        batch = http.get_json(url, params)
        if not batch:
            break
        rows.extend(kline_row(k) for k in batch)
        cur = int(batch[-1][0]) + 1
        if stop_on_short and len(batch) < PAGE:
            break
    return rows


def archive_tag(symbol: str, interval: str, month: pd.Period) -> str:
    """File stem of an archive object: ``BTCUSDT-4h-2024-01``."""
    return f"{symbol}-{interval}-{month.year:04d}-{month.month:02d}"


def monthly_url(symbol: str, interval: str, month: pd.Period) -> str:
    return f"{VISION_MONTHLY}/{symbol}/{interval}/{archive_tag(symbol, interval, month)}.zip"


def daily_url(symbol: str, interval: str, month: pd.Period, day: int) -> str:
    return f"{VISION_DAILY}/{symbol}/{interval}/{archive_tag(symbol, interval, month)}-{day:02d}.zip"


def unzip_first(blob: bytes) -> bytes:
    """The first member of a zip archive."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        return z.read(z.namelist()[0])


def _zip_rows(blob: bytes | None) -> list[list]:
    if blob is None:
        return []
    text = unzip_first(blob).decode("utf-8")
    return [kline_row(r) for r in csv.reader(io.StringIO(text)) if r and r[0].isdigit()]


def _tag(e) -> str:
    return e.tag.rsplit("}", 1)[-1]


def s3_list(http: Http, prefix: str) -> tuple[list[str], list[str]]:
    """(keys, common prefixes) of the archive under ``prefix`` with ``/`` as delimiter, every page followed (S3
    marker paging: ``NextMarker`` when given, else the last key or prefix of the page)."""
    keys, prefixes, marker = [], [], ""
    while True:
        url = f"{VISION_LIST}?prefix={prefix}&delimiter=/" + (f"&marker={marker}" if marker else "")
        blob = http.get_bytes(url)
        if blob is None:
            break
        root = ET.fromstring(blob)
        page_keys = [e.text or "" for e in root.iter() if _tag(e) == "Key"]
        page_pre = [e.text or "" for e in root.iter() if _tag(e) == "Prefix" and e.text and e.text != prefix]
        keys += page_keys
        prefixes += page_pre
        flags = {_tag(e): (e.text or "").strip() for e in root if _tag(e) in ("IsTruncated", "NextMarker")}
        last = flags.get("NextMarker") or max(page_keys + page_pre, default="")
        if flags.get("IsTruncated") != "true" or not last:
            break
        marker = last
    return keys, prefixes


def archive_symbols(http: Http, quote: str = "USDT") -> list[str]:
    """Every USD-M futures symbol of the archive with monthly klines whose name ends with ``quote``
    (``""`` = any quote), ascending. Dated contracts (``BTCUSDT_240628``) are left out: they expire."""
    _, prefixes = s3_list(http, "data/futures/um/monthly/klines/")
    names = (p.rstrip("/").rsplit("/", 1)[-1] for p in prefixes)
    return sorted(n for n in names if n.endswith(quote) and "_" not in n)


def vision_months(symbol: str, interval: str, http: Http) -> list[pd.Period]:
    """The months whose monthly zip exists in the archive (S3 listing, ``.CHECKSUM`` keys ignored), ascending."""
    keys, _ = s3_list(http, f"data/futures/um/monthly/klines/{symbol}/{interval}/")
    stem = f"{symbol}-{interval}-"
    months = set()
    for key in keys:
        name = key.rsplit("/", 1)[-1]
        if name.startswith(stem) and name.endswith(".zip"):
            try:
                months.add(pd.Period(name[len(stem):-4], freq="M"))
            except ValueError:
                continue
    return sorted(months)


def _now() -> pd.Timestamp:
    """The current UTC time (one place, so tests can fix it)."""
    return pd.Timestamp.now(tz="UTC")


def _vision_fetch(http: Http, symbol: str, interval: str, lo: int, hi: int) -> tuple[list[list], bool]:
    """(rows, listed): the listed monthly zips overlapping [lo, hi), plus daily zips of the months after the last
    listed one that may not be archived yet: only the current UTC month and the one before it (the archive publishes
    a month's zip a few days after it closes), so a delisted coin asks for no daily zip at all. ``listed`` is False
    when the archive has no monthly zip of the coin."""
    listed = vision_months(symbol, interval, http)
    if not listed or hi <= lo:
        return [], bool(listed)
    first, last = pd.Timestamp(lo, unit="ms").to_period("M"), pd.Timestamp(hi - 1, unit="ms").to_period("M")
    rows = []
    for month in listed:
        if first <= month <= last:
            rows.extend(_zip_rows(http.get_bytes(monthly_url(symbol, interval, month))))
    open_from = _now().tz_localize(None).to_period("M") - 1
    for month in pd.period_range(max(first, listed[-1] + 1, open_from), last, freq="M"):
        for day in pd.date_range(month.start_time, month.end_time.normalize(), freq="D"):
            if (day + pd.Timedelta(days=1)).value // 1_000_000 <= lo or day.value // 1_000_000 >= hi:
                continue
            rows.extend(_zip_rows(http.get_bytes(daily_url(symbol, interval, month, day.day))))
    return rows, True


def _vision_rows(http: Http, symbol: str, interval: str, lo: int, hi: int) -> list[list]:
    return _vision_fetch(http, symbol, interval, lo, hi)[0]


def vision_klines(symbol: str, interval: str, start, end, http: Http | None = None) -> pd.DataFrame:
    """Candles of ``symbol`` from the public archive between ``start`` and ``end`` (anything ``pd.Timestamp`` reads,
    UTC) as a frame indexed by the bar OPEN time with float OHLCV + quote_volume / trades (no file is written)."""
    def ms(t) -> int:
        t = pd.Timestamp(t)
        return int((t.tz_localize("UTC") if t.tzinfo is None else t).timestamp() * 1000)

    lo, hi = ms(start), ms(end)
    rows = _vision_rows(http or Http(), symbol, interval, lo, hi)
    frame = pd.DataFrame(rows, columns=CSV_HEADER).drop_duplicates("timestamp").sort_values("timestamp")
    frame = frame[(frame["timestamp"] >= lo) & (frame["timestamp"] < hi)]
    out = frame[[*OHLCV_COLUMNS, QUOTE_VOLUME_COL, "trades"]].astype(float)
    out.index = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    return out


def recent_klines(symbol: str, interval: str, bars: int, http: Http | None = None, now=None, *,
                  tries: int = 3, pause: float = 1.0, url: str = FUTURES_KLINES) -> pd.DataFrame:
    """The last ``bars`` CLOSED candles of ``symbol`` from the live futures API, as a frame indexed by the bar OPEN time
    (UTC) with float OHLCV + quote_volume / trades (nothing is written). A bar still open at ``now`` (default: the
    clock) is dropped: its numbers change until it closes, so a model must never see it. Retries a failed request
    ``tries`` times, ``pause`` seconds x the attempt apart; the last error is raised. ``url``: the klines endpoint
    (default the USDT-perpetual futures API, which Binance refuses from some countries with HTTP 451; the spot mirror
    ``https://data-api.binance.vision/api/v3/klines`` has the same row format but SPOT prices, not the futures ones
    the models trained on)."""
    import time

    if bars < 1:
        raise ValueError("recent_klines: bars must be >= 1")
    http, step = http or Http(), tf_timedelta(interval)
    now_ms = int((pd.Timestamp.now(tz="UTC") if now is None else _utc(now)).timestamp() * 1000)
    lo = now_ms - (bars + 1) * int(step.total_seconds() * 1000)
    for attempt in range(1, tries + 1):
        try:
            rows = _futures_rows(http, symbol, interval, lo, now_ms, url, stop_on_short=False)
            break
        except Exception:
            if attempt == tries:
                raise
            time.sleep(pause * attempt)
    if not rows:
        raise ValueError(f"recent_klines: the API returned no candles for {symbol} {interval}")
    frame = pd.DataFrame(rows, columns=CSV_HEADER).drop_duplicates("timestamp").sort_values("timestamp")
    frame = frame[frame["timestamp"] + int(step.total_seconds() * 1000) <= now_ms].tail(bars)   # closed bars only
    if frame.empty:
        when = pd.Timestamp(now_ms, unit="ms")
        raise ValueError(f"recent_klines: no closed candle of {symbol} {interval} before {when}")
    out = frame[[*OHLCV_COLUMNS, QUOTE_VOLUME_COL, "trades"]].astype(float)
    out.index = pd.to_datetime(frame["timestamp"].astype("int64"), unit="ms", utc=True)
    out.index.name = "timestamp"
    return out


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _fetch_symbol(s: SourceSettings, name: str, http: Http) -> tuple[int, int | None, int | None, bool]:
    """(rows added, first ts, last ts, in_archive); in_archive is False only for a vision coin the archive lacks."""
    path = raw_path(s, name)
    last = _last_ts(path)
    lo = max(_ms(s.start), (last + 1) if last is not None else 0)
    hi = _ms(s.end) or 2 ** 62
    listed = True
    if s.fetch == "futures":
        rows = _futures_rows(http, name, s.interval, lo, hi)
    else:
        hi = min(hi, int(_now().timestamp() * 1000))
        rows, listed = _vision_fetch(http, name, s.interval, lo, hi)
    rows = sorted((r for r in rows if lo <= r[0] < hi), key=lambda r: r[0])
    if rows:
        _append(path, rows)
    return len(rows), (rows[0][0] if rows else None), (rows[-1][0] if rows else None), listed


def fetch_symbol(s: SourceSettings, name: str, http: Http | None = None) -> int:
    """Download `name` (resuming after the last stored row); returns how many rows were added."""
    return _fetch_symbol(s, name, http or Http())[0]


def file_stats(path: Path, interval_ms: int) -> dict:
    """Quality counters of one candle file, read from the file itself."""
    n = gaps = missing = zero_vol = bad = 0
    first = last = prev = None
    max_gap = 0
    with _open_text(path, "r") as f:
        reader = csv.reader(f)
        header = next(reader, None) or []
        idx = {c: i for i, c in enumerate(header)}
        for row in reader:
            try:
                ts = int(row[0])
                o, h, lo, c, v = (float(row[idx[k]]) for k in OHLCV_COLUMNS)
            except (ValueError, IndexError, KeyError):
                bad += 1
                continue
            n += 1
            first = ts if first is None else first
            last = ts
            if prev is not None and ts - prev > interval_ms:
                gaps += 1
                missing += (ts - prev) // interval_ms - 1
                max_gap = max(max_gap, ts - prev)
            prev = ts
            zero_vol += v == 0
            bad += not (lo <= min(o, c) and max(o, c) <= h and lo > 0)
        extended = header == CSV_HEADER
    return {"n_candles": n, "first_candle_utc": fmt_dt(first) if first else "",
            "last_candle_utc": fmt_dt(last) if last else "", "n_gaps": gaps, "missing_candles": missing,
            "max_gap_hours": round(max_gap / 3_600_000, 2), "zero_volume_candles": zero_vol, "bad_ohlc_rows": bad,
            "extended_columns": extended}


def read_registry(s: SourceSettings) -> list[dict]:
    path = Path(s.root) / s.registry_path
    if not path.exists():
        raise FileNotFoundError(f"asset registry not found: {path}")
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("name")]


def update_registry(s: SourceSettings, names: list[str]) -> int:
    """Rebuild the registry rows of `names` from their files; other rows and extra columns are kept."""
    path = Path(s.root) / s.registry_path
    rows = {r["name"]: r for r in read_registry(s)} if path.exists() else {}
    extra = []
    if path.exists():
        with open(path, newline="", encoding="utf-8-sig") as f:
            extra = [c for c in (csv.DictReader(f).fieldnames or []) if c and c not in REGISTRY_COLUMNS]
    ms = int(tf_timedelta(s.interval).total_seconds() * 1000)
    for name in names:
        p = raw_path(s, name)
        if p.exists():
            rows[name] = {**rows.get(name, {"name": name}), "interval": s.interval, "file": p.name,
                          **file_stats(p, ms)}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_COLUMNS + extra, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows[k] for k in sorted(rows))
    os.replace(tmp, path)
    return len(rows)


def _print_flush(line: str) -> None:
    print(line, flush=True)


def fetch_all(s: SourceSettings, names: list[str], http: Http | None = None,
              report: Callable[[str], None] | None = None) -> dict[str, int]:
    """Download every coin of `names` (`s.fetch` picks the source) and refresh the registry.

    One report line per finished coin (``report``, default print) and a summary; a coin that raises is recorded
    (-1 in the result) and does not stop the others."""
    if s.fetch not in ("futures", "vision"):
        raise ValueError(f"SourceSettings.fetch must be 'futures' or 'vision', got {s.fetch!r}")
    http, report = http or Http(), report or _print_flush
    total, added, failed, empty = len(names), {}, [], 0

    def job(name: str):
        t0 = time.monotonic()
        return (*_fetch_symbol(s, name, http), time.monotonic() - t0)

    with ThreadPoolExecutor(max_workers=max(1, min(s.fetch_workers, total))) as pool:
        futures = {pool.submit(job, n): n for n in names}
        for i, fut in enumerate(as_completed(futures), 1):
            name, tag = futures[fut], f"[{i}/{total}]"
            try:
                n, first, last, listed, secs = fut.result()
            except Exception as e:   # one coin must not stop the rest
                added[name] = -1
                failed.append(name)
                report(f"{tag} !! {name}: error {type(e).__name__}: {e}")
                continue
            added[name] = n
            if n:
                report(f"{tag} ok {name}: +{n:,} rows ({fmt_dt(first)[:16]} .. {fmt_dt(last)[:16]} UTC) {secs:.1f} s")
            else:
                empty += 1
                report(f"{tag} -- {name}: " + ("no new rows" if listed else "not in the archive"))
    ok = [n for n in names if added.get(n, -1) >= 0]
    update_registry(s, ok)
    report(f"done {total - empty - len(failed)}, empty {empty}, failed {len(failed)}")
    if failed:
        report("exclude: " + json.dumps(sorted(failed)))
    return {n: added[n] for n in names}
