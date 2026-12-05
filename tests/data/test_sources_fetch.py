"""Raw sources: the reference project's file layout is read and written, downloads run against a fake network."""

import csv
import gzip
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.data import fetch as fetch_mod
from nig_timenet_torch.data.fetch import (
    CSV_HEADER,
    FAPI,
    VISION,
    VISION_LIST,
    Http,
    archive_symbols,
    fetch_all,
    kline_row,
    raw_path,
    read_registry,
    update_registry,
    vision_months,
)
from nig_timenet_torch.data.settings import SourceSettings
from nig_timenet_torch.data.sources import make_loader, resolve_coins, synthetic_market

HOUR = 3_600_000
T0 = int(pd.Timestamp("2025-03-01", tz="UTC").timestamp() * 1000)


def klines(n, start=T0, step=HOUR):
    return [[start + i * step, f"{100 + i}", f"{101 + i}", f"{99 + i}", f"{100.5 + i}", "10",
             start + (i + 1) * step - 1, "1005", 7, "5", "502", "0"] for i in range(n)]


class FakeHttp(Http):
    """/fapi pages of 1500 rows from a fixed list, and archive zips for the months/days it knows."""

    def __init__(self, rows, zips=None):
        self.rows, self.zips, self.calls = rows, zips or {}, []

    def get_json(self, url, params=None):
        self.calls.append((url, dict(params or {})))
        lo, hi = params["startTime"], params.get("endTime", 2 ** 62)
        return [r for r in self.rows if lo <= r[0] <= hi][:params["limit"]]

    def get_bytes(self, url):
        self.calls.append((url, None))
        return self.zips.get(url)


def zip_of(rows, header=True):
    buf = io.StringIO()
    w = csv.writer(buf)
    if header:
        w.writerow(["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "count",
                    "taker_buy_volume", "taker_buy_quote_volume", "ignore"])
    w.writerows(rows)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("data.csv", buf.getvalue())
    return out.getvalue()


def listing(symbol, interval, months, truncate_at=None):
    """Fake S3 listing answers {url: xml}: monthly zips + their .CHECKSUM keys; optionally paged (1 key a page)."""
    pre = f"data/futures/um/monthly/klines/{symbol}/{interval}/"
    keys = [f"{pre}{symbol}-{interval}-{m}.zip{ext}" for m in months for ext in ("", ".CHECKSUM")]

    def xml(chunk, more):
        body = "".join(f"<Contents><Key>{k}</Key><Size>1</Size></Contents>" for k in chunk)
        return (f'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
                f"<IsTruncated>{'true' if more else 'false'}</IsTruncated>{body}</ListBucketResult>").encode()

    base = f"{VISION_LIST}?prefix={pre}&delimiter=/"
    if not truncate_at:
        return {base: xml(keys, False)}
    out, marker = {}, ""
    for i in range(0, len(keys), truncate_at):
        chunk = keys[i:i + truncate_at]
        out[base + (f"&marker={marker}" if marker else "")] = xml(chunk, i + truncate_at < len(keys))
        marker = chunk[-1]
    return out


def ms_of(day):
    return int(pd.Timestamp(day, tz="UTC").timestamp() * 1000)


def settings(tmp_path, **kw):
    return SourceSettings(root=str(tmp_path), coins=("AAAUSDT",), **kw)


def test_files_layout_uses_the_reference_names(tmp_path):
    s = settings(tmp_path, fetch="futures")
    assert raw_path(s, "AAAUSDT") == tmp_path / "history_1h" / "AAAUSDT.csv"
    fetch_all(s, ["AAAUSDT"], FakeHttp(klines(30)))
    with open(tmp_path / "history_1h" / "AAAUSDT.csv", newline="") as f:
        assert next(csv.reader(f)) == CSV_HEADER
    reg = read_registry(s)
    assert reg[0]["name"] == "AAAUSDT" and reg[0]["file"] == "AAAUSDT.csv" and reg[0]["n_candles"] == "30"
    assert (tmp_path / "crypto_data" / "asset_registry.csv").exists()


def test_loader_reads_csv_gz_and_parquet_and_both_time_columns(tmp_path):
    s = settings(tmp_path, fetch="futures")
    fetch_all(s, ["AAAUSDT"], FakeHttp(klines(30)))
    plain = make_loader(SourceSettings(root=str(tmp_path), coins=("AAAUSDT",)))("AAAUSDT")
    assert plain.index.tz is not None and list(plain.columns) == ["open", "high", "low", "close", "volume"]
    assert len(plain) == 30 and plain.index.is_monotonic_increasing
    folder = tmp_path / "history_1h"
    with open(folder / "AAAUSDT.csv", "rb") as f, gzip.open(folder / "BBBUSDT.csv.gz", "wb") as g:
        g.write(f.read())
    gz = make_loader(SourceSettings(root=str(tmp_path), coins=("BBBUSDT",)))("BBBUSDT")      # .gz fallback
    pd.testing.assert_frame_equal(plain, gz)
    pd.DataFrame(klines(5), columns=range(12)).iloc[:, :6].set_axis(
        ["timestamp", "open", "high", "low", "close", "volume"], axis=1).to_csv(folder / "CCCUSDT.csv", index=False)
    only_ts = make_loader(SourceSettings(root=str(tmp_path), coins=("CCCUSDT",)))("CCCUSDT")   # ms timestamps only
    assert only_ts.index[0] == pd.Timestamp(T0, unit="ms", tz="UTC")
    plain.to_parquet(folder / "ohlc_DDDUSDT_1h.parquet")
    pq = make_loader(SourceSettings(root=str(tmp_path), coins=("DDDUSDT",), pattern="ohlc_{name}_{interval}.parquet"))
    assert len(pq("DDDUSDT")) == 30


def test_missing_file_and_folder_are_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="candle folder"):
        make_loader(SourceSettings(root=str(tmp_path / "nowhere")))
    (tmp_path / "history_1h").mkdir()
    with pytest.raises(FileNotFoundError, match="NOPEUSDT"):
        make_loader(SourceSettings(root=str(tmp_path)))("NOPEUSDT")


def test_tail_start_end_bounds(tmp_path):
    s = settings(tmp_path, fetch="futures")
    fetch_all(s, ["AAAUSDT"], FakeHttp(klines(48)))
    cut = make_loader(SourceSettings(root=str(tmp_path), start="2025-03-01 10:00", end="2025-03-02 00:00"))("AAAUSDT")
    assert cut.index[0] == pd.Timestamp("2025-03-01 10:00", tz="UTC") and len(cut) == 14


def test_futures_download_pages_and_resumes(tmp_path):
    rows = klines(3200)
    s = settings(tmp_path, fetch="futures", start="2025-03-01")
    http = FakeHttp(rows[:2000])
    assert fetch_all(s, ["AAAUSDT"], http) == {"AAAUSDT": 2000}
    assert [c[0] for c in http.calls] == [f"{FAPI}/fapi/v1/klines"] * 2                 # two pages
    http2 = FakeHttp(rows)
    assert fetch_all(s, ["AAAUSDT"], http2) == {"AAAUSDT": 1200}                           # only the new tail
    assert http2.calls[0][1]["startTime"] == rows[1999][0] + 1
    assert len(make_loader(SourceSettings(root=str(tmp_path)))("AAAUSDT")) == 3200
    assert read_registry(s)[0]["n_gaps"] == "0"


def test_vision_download_monthly_then_daily(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod, "_now", lambda: pd.Timestamp("2024-02-02 12:00", tz="UTC"))
    jan = [r for r in klines(24 * 31, start=int(pd.Timestamp("2024-01-01", tz="UTC").timestamp() * 1000))]
    feb_day1 = klines(24, start=int(pd.Timestamp("2024-02-01", tz="UTC").timestamp() * 1000))
    base = f"{VISION}/data/futures/um"
    zips = {**listing("AAAUSDT", "1h", ["2024-01"]),
            f"{base}/monthly/klines/AAAUSDT/1h/AAAUSDT-1h-2024-01.zip": zip_of(jan),
            f"{base}/daily/klines/AAAUSDT/1h/AAAUSDT-1h-2024-02-01.zip": zip_of(feb_day1, header=False)}
    s = settings(tmp_path, fetch="vision", start="2024-01-01", end="2024-02-02")
    assert fetch_all(s, ["AAAUSDT"], FakeHttp([], zips)) == {"AAAUSDT": 24 * 31 + 24}


def test_registry_rows_are_rebuilt_from_files_and_other_rows_kept(tmp_path):
    s = settings(tmp_path, fetch="futures")
    fetch_all(s, ["AAAUSDT"], FakeHttp(klines(10)))
    s2 = SourceSettings(root=str(tmp_path), coins=("BBBUSDT",), fetch="futures")
    fetch_all(s2, ["BBBUSDT"], FakeHttp(klines(12)))
    assert {r["name"]: r["n_candles"] for r in read_registry(s)} == {"AAAUSDT": "10", "BBBUSDT": "12"}
    assert update_registry(s, ["AAAUSDT"]) == 2


def test_all_global_means_the_whole_registry(tmp_path):
    s = settings(tmp_path, fetch="futures")
    fetch_all(s, ["AAAUSDT"], FakeHttp(klines(10)))
    assert resolve_coins(SourceSettings(root=str(tmp_path), categories=("all_global",))) == ["AAAUSDT"]


def test_resolve_coins_rules():
    assert resolve_coins(SourceSettings(coins=("A", "B"), exclude=("B",))) == ["A"]
    assert "BTCUSDT" in resolve_coins(SourceSettings(categories=("Large_Caps",)))
    with pytest.raises(ValueError, match="twice"):
        resolve_coins(SourceSettings(coins=("A", "A")))
    with pytest.raises(ValueError, match="unknown coin categories"):
        resolve_coins(SourceSettings(categories=("Nope",)))


def test_kline_row_and_synthetic_source_are_deterministic():
    assert kline_row(klines(1)[0])[:2] == [T0, "2025-03-01 00:00:00"]
    a, b = synthetic_market(["X", "Y"], 3, 5), synthetic_market(["X", "Y"], 3, 5)
    pd.testing.assert_frame_equal(a["Y"], b["Y"])
    assert not np.allclose(a["X"]["close"].to_numpy(), a["Y"]["close"].to_numpy())
    assert len(a["X"]) == 72


def test_normalize_tf_is_the_one_timeframe_normaliser():
    """'1d' -> '1D' (pandas 3 deprecates the lowercase day/week spellings); anything else unchanged."""
    from nig_timenet_torch.data.sources import normalize_tf
    assert normalize_tf("1d") == "1D" and normalize_tf("2w") == "2W"
    assert normalize_tf("4h") == "4h" and normalize_tf("1D") == "1D" and normalize_tf("15min") == "15min"
    with pytest.raises(TypeError, match="timeframe must be a string"):
        normalize_tf(4)


def test_resample_ohlcv_combines_bars_and_keeps_only_full_ones():
    """1h -> 4h the old project's way: open first / high max / low min / close last / volume sum, and
    only groups with the FULL count of base bars survive (a partial trailing group or a gap is dropped)."""
    from nig_timenet_torch.data.sources import resample_ohlcv
    hours = pd.date_range("2026-01-01", periods=10, freq="1h", tz="UTC")  # two full groups + a 2-bar partial
    df = pd.DataFrame(
        {"open": [1, 2, 2, 2, 4, 5, 5, 5, 7, 8], "high": [3, 5, 4, 4, 6, 8, 7, 7, 9, 9],
         "low": [0.5, 1, 1, 1, 3, 4, 4, 4, 6, 6], "close": [2, 2, 2, 4, 5, 5, 5, 7, 8, 8],
         "volume": [2, 3, 2, 3, 4, 5, 4, 5, 6, 6]}, index=hours)
    out = resample_ohlcv(df, "4h")
    assert len(out) == 2 and list(out.index) == [hours[0], hours[4]]  # the 2-bar partial group is gone
    first = out.iloc[0]
    assert first["open"] == 1 and first["high"] == 5 and first["low"] == 0.5
    assert first["close"] == 4 and first["volume"] == 10
    assert resample_ohlcv(df, "1h") is df  # the base timeframe is a no-op, same object
    with pytest.raises(ValueError, match="cannot be split"):
        resample_ohlcv(df, "30min")  # a target finer than the base can never be built


def test_vision_months_parses_listing_pages_and_skips_checksums():
    http = FakeHttp([], listing("AAAUSDT", "15m", ["2024-06", "2024-07", "2024-09"], truncate_at=2))
    assert vision_months("AAAUSDT", "15m", http) == [pd.Period(m, freq="M") for m in ("2024-06", "2024-07", "2024-09")]
    assert len(http.calls) == 3 and "&marker=" in http.calls[1][0]
    assert vision_months("ZZZUSDT", "15m", FakeHttp([], {})) == []


def vision_fixture(tmp_path, months, daily_days=(), **kw):
    base = f"{VISION}/data/futures/um"
    zips = listing("AAAUSDT", "1h", months)
    for m in months:
        zips[f"{base}/monthly/klines/AAAUSDT/1h/AAAUSDT-1h-{m}.zip"] = zip_of(klines(24, start=ms_of(f"{m}-01")))
    for d in daily_days:
        zips[f"{base}/daily/klines/AAAUSDT/1h/AAAUSDT-1h-{d}.zip"] = zip_of(klines(24, start=ms_of(d)), header=False)
    return settings(tmp_path, fetch="vision", **kw), FakeHttp([], zips)


def test_vision_requests_only_listed_months_and_daily_after_the_last(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_mod, "_now", lambda: pd.Timestamp("2024-06-10", tz="UTC"))
    s, http = vision_fixture(tmp_path, ["2024-03", "2024-05"], ["2024-06-01"], start="2024-01-01", end="2024-06-03")
    lines = []
    assert fetch_all(s, ["AAAUSDT"], http, report=lines.append) == {"AAAUSDT": 72}
    urls = [c[0] for c in http.calls if c[0].startswith(VISION)]
    assert urls[:2] == [f"{VISION}/data/futures/um/monthly/klines/AAAUSDT/1h/AAAUSDT-1h-{m}.zip"
                        for m in ("2024-03", "2024-05")]
    assert all("/daily/" in u and "2024-06-" in u for u in urls[2:]) and len(urls) == 4   # day 1, 2 (day 3 is >= hi)
    assert not any("2024-04" in u or "2024-01" in u or "2024-02" in u for u in urls)      # no gap/leading fallback
    assert lines[0].startswith("[1/1] ok AAAUSDT: +72 rows (2024-03-01 00:00 .. 2024-06-01 23:00 UTC) ")
    assert lines[1] == "done 1, empty 0, failed 0"



def test_vision_delisted_coin_asks_for_no_daily_zip(tmp_path, monkeypatch):
    """A coin whose last monthly zip is years old (delisted): no daily zip of the months after it is requested,
    only the current month and the one before it may be missing from the monthly archive."""
    monkeypatch.setattr(fetch_mod, "_now", lambda: pd.Timestamp("2026-12-05", tz="UTC"))
    s, http = vision_fixture(tmp_path, ["2023-03", "2023-05"], start="2023-01-01", end="2026-10-01")
    assert fetch_all(s, ["AAAUSDT"], http, report=lambda _: None) == {"AAAUSDT": 48}
    assert not any("/daily/" in c[0] for c in http.calls)


def test_vision_months_outside_the_window_are_not_requested(tmp_path):
    s, http = vision_fixture(tmp_path, ["2024-03", "2024-05"], start="2024-05-01", end="2024-05-20")
    assert fetch_all(s, ["AAAUSDT"], http, report=lambda _: None) == {"AAAUSDT": 24}
    assert [c[0] for c in http.calls if "monthly/klines/AAAUSDT/1h/AAAUSDT" in c[0]] == [
        f"{VISION}/data/futures/um/monthly/klines/AAAUSDT/1h/AAAUSDT-1h-2024-05.zip"]


def test_vision_coin_not_listed_gives_no_rows_and_a_line(tmp_path):
    s = settings(tmp_path, fetch="vision", start="2024-01-01", end="2024-03-01")
    http, lines = FakeHttp([], {}), []
    assert fetch_all(s, ["AAAUSDT"], http, report=lines.append) == {"AAAUSDT": 0}
    assert len(http.calls) == 1                                                            # only the listing
    assert lines[0] == "[1/1] -- AAAUSDT: not in the archive" and lines[1] == "done 0, empty 1, failed 0"
    assert not raw_path(s, "AAAUSDT").exists()


class Boom(FakeHttp):
    def get_json(self, url, params=None):
        if params["symbol"] == "BADUSDT":
            raise RuntimeError("boom")
        return super().get_json(url, params)


def test_one_failing_coin_does_not_stop_the_others(tmp_path):
    s = SourceSettings(root=str(tmp_path), coins=("AAAUSDT", "BADUSDT", "CCCUSDT"), fetch="futures")
    lines = []
    out = fetch_all(s, ["AAAUSDT", "BADUSDT", "CCCUSDT"], Boom(klines(10)), report=lines.append)
    assert out == {"AAAUSDT": 10, "BADUSDT": -1, "CCCUSDT": 10}
    assert any("!! BADUSDT: error RuntimeError: boom" in ln for ln in lines)
    assert "done 2, empty 0, failed 1" in lines and lines[-1] == 'exclude: ["BADUSDT"]'
    assert {r["name"] for r in read_registry(s)} == {"AAAUSDT", "CCCUSDT"}


def test_new_file_is_written_via_tmp_and_replaced(tmp_path):
    s = settings(tmp_path, fetch="futures")
    fetch_all(s, ["AAAUSDT"], FakeHttp(klines(5)), report=lambda _: None)
    assert sorted(p.name for p in (tmp_path / "history_1h").iterdir()) == ["AAAUSDT.csv"]
    gz = SourceSettings(root=str(tmp_path), coins=("BBBUSDT",), fetch="futures", pattern="{name}.csv.gz")
    fetch_all(gz, ["BBBUSDT"], FakeHttp(klines(5)), report=lambda _: None)
    assert (tmp_path / "history_1h" / "BBBUSDT.csv.gz").read_bytes()[:2] == b"\x1f\x8b"
    assert not list((tmp_path / "history_1h").glob("*.tmp"))


def prefix_listing(names, per_page):
    """Fake S3 listing of the klines root: CommonPrefixes only, ``per_page`` a page, NextMarker on truncated pages."""
    root = "data/futures/um/monthly/klines/"
    base = f"{VISION_LIST}?prefix={root}&delimiter=/"
    out, marker = {}, ""
    for i in range(0, len(names), per_page):
        chunk = [f"{root}{n}/" for n in names[i:i + per_page]]
        more = i + per_page < len(names)
        body = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in chunk)
        nxt = f"<NextMarker>{chunk[-1]}</NextMarker>" if more else ""
        out[base + (f"&marker={marker}" if marker else "")] = (
            f'<?xml version="1.0"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'
            f"<Prefix>{root}</Prefix><IsTruncated>{'true' if more else 'false'}</IsTruncated>{nxt}{body}"
            f"</ListBucketResult>").encode()
        marker = chunk[-1]
    return out


def test_archive_symbols_follows_pages_and_filters_quote_and_dated():
    names = ["1000PEPEUSDT", "AAAUSDTSETTLED", "BTCUSDC", "BTCUSDT", "BTCUSDT_240628", "ETHBTC", "ETHUSDT"]
    http = FakeHttp([], prefix_listing(names, per_page=3))
    assert archive_symbols(http) == ["1000PEPEUSDT", "BTCUSDT", "ETHUSDT"]
    assert len(http.calls) == 3
    assert archive_symbols(FakeHttp([], prefix_listing(names, 3)), quote="USDC") == ["BTCUSDC"]
    assert archive_symbols(FakeHttp([], prefix_listing(names, 3)), quote="") == [
        "1000PEPEUSDT", "AAAUSDTSETTLED", "BTCUSDC", "BTCUSDT", "ETHBTC", "ETHUSDT"]
