"""Stage P2, builder A: sources, QC checks and the frame converter of the raw store."""

import gzip

import numpy as np
import pandas as pd
import pytest

from nig_timenet_torch.data.fetch import CSV_HEADER
from nig_timenet_torch.data.sources import resample_ohlcv, synthetic_market
from nig_timenet_torch.data.store import frames
from nig_timenet_torch.data.store.qc import QC_CHECKS
from nig_timenet_torch.data.store.qc import catalog as _qc_catalog  # noqa: F401
from nig_timenet_torch.data.store.sources import REQUIRED_COLUMNS, SOURCES
from nig_timenet_torch.data.store.sources import catalog as _src_catalog  # noqa: F401

M15 = 900_000
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")
T0 = 1_735_689_600_000  # 2025-01-01


def run(check, cols, base_ms=M15, **params):
    comp, p = QC_CHECKS.resolve({"name": check, "params": params})
    return comp.fn(cols, p, base_ms)


def synth(days=3, name="AAA"):
    comp, p = SOURCES.resolve({"name": "synthetic", "params": {"days": days, "seed": 1}})
    return comp.fn(p, name)


def mk(o, h, low, c, v, ts=None):
    n = len(c)
    ts = np.arange(n, dtype="int64") * M15 if ts is None else np.asarray(ts, dtype="int64")
    f = lambda x: np.asarray(x, dtype="float64")  # noqa: E731
    return {"ts": ts, "open": f(o), "high": f(h), "low": f(low), "close": f(c), "volume": f(v)}


# ---- registration ----
def test_catalogs_register_everything():
    assert set(SOURCES.names()) >= {"csv_files", "synthetic"}
    assert set(QC_CHECKS.names()) >= {"stale", "bad_ohlc", "bad_volume", "off_grid", "after_gap"}


# ---- synthetic source ----
def test_synthetic_contract():
    d = synth()
    assert set(d) == set(REQUIRED_COLUMNS) and d["ts"].dtype == np.int64 and len(d["ts"]) == 3 * 96
    assert (np.diff(d["ts"]) == M15).all() and d["close"].dtype == np.float64
    assert np.array_equal(d["close"], synth()["close"]) and not np.array_equal(d["close"], synth(name="BBB")["close"])


# ---- frame converter ----
@pytest.mark.parametrize("tf", ["1h", "4h", "1D"])
def test_resample_equals_resample_ohlcv(tf):
    df = synthetic_market(["AAA"], 3, 5, "15m")["AAA"]
    ref = resample_ohlcv(df, tf, base="15m")
    cols = {"ts": ((df.index - EPOCH) // pd.Timedelta(milliseconds=1)).to_numpy("int64"),
            **{c: df[c].to_numpy() for c in ("open", "high", "low", "close", "volume")}}
    out = frames.resample(cols, M15, tf)
    assert np.array_equal(out["ts"], ((ref.index - EPOCH) // pd.Timedelta(milliseconds=1)).to_numpy("int64"))
    for c in ("open", "high", "low", "close"):
        assert np.array_equal(out[c], ref[c].to_numpy())
    assert np.allclose(out["volume"], ref["volume"].to_numpy())


def test_resample_partial_and_gap_buckets_dropped():
    n = 24  # 6 hours from 00:00
    c = np.arange(1, n + 1, dtype=float)
    cols = mk(c, c + 1, c - 0.5, c, np.ones(n))
    keep = np.ones(n, bool)
    keep[5] = False            # gap inside hour 1 -> dropped
    keep[-1] = False           # partial last hour -> dropped
    cols = {k: v[keep] for k, v in cols.items()}
    out = frames.resample(cols, M15, "1h")
    assert out["ts"].tolist() == [0, 2 * 3_600_000, 3 * 3_600_000, 4 * 3_600_000]
    assert out["volume"].tolist() == [4, 4, 4, 4]
    assert out["open"][0] == 1 and out["close"][0] == 4 and out["high"][0] == 5 and out["low"][0] == 0.5


def test_resample_rules():
    d = synth(1)
    assert frames.resample(d, M15, "15m") is d
    with pytest.raises(ValueError, match="finer"):
        frames.resample(d, M15 * 4, "15m")
    with pytest.raises(ValueError, match="divide one day"):
        frames.resample(d, M15, "7h")
    assert frames.frame_ms("1d") == 86_400_000 and frames.frame_ms("4h") == 14_400_000
    off = dict(d)
    off["ts"] = d["ts"] + 1
    assert len(frames.resample(off, M15, "1h")["ts"]) == 0


def test_resample_sum_columns():
    d = synth(1)
    d["trades"] = np.ones(len(d["ts"]))
    d["quote_volume"] = d["volume"] * 2
    out = frames.resample(d, M15, "1h")
    assert (out["trades"] == 4).all() and np.allclose(out["quote_volume"], out["volume"] * 2)


# ---- stale: direct port of the TF reference on hand-made series ----
def tf_ref(o, h, low, c, v, min_run):
    n = len(c)
    prev = np.r_[np.nan, c[:-1]]
    flat = (v == 0) & (o == h) & (h == low) & (low == c)
    real = (v > 0) & ((h > low) | ((c != prev) & ~np.isnan(prev)))
    idx = np.where(real)[0]
    t = int(idx[-1]) + 1 if len(idx) else 0
    out = np.zeros(n, bool)
    if n - t >= min_run:
        out[t:] = True
    i = 0
    while i < n:
        if flat[i]:
            j = i
            while j < n and flat[j]:
                j += 1
            if j - i >= min_run:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def series():
    price = list(np.linspace(10, 11, 30))
    o, h, low, c, v = [], [], [], [], []

    def add(p, vol, spread=0.1):
        for lst, x in ((o, p), (c, p), (h, p + spread), (low, p - spread), (v, vol)):
            lst.append(x)

    for p in price[:10]:
        add(p, 5)
    for _ in range(3):            # short flat run (< min_run) kept
        add(price[9], 0, 0)
    for p in price[10:20]:
        add(p, 5)
    for _ in range(8):            # long flat zero-volume run inside the history
        add(price[19], 0, 0)
    for p in price[20:25]:
        add(p, 5)
    for _ in range(4):            # volume > 0 flat bars, live
        add(price[24], 2, 0)
    add(price[25], 3)             # last real trade
    for _ in range(9):            # dead tail
        add(price[25], 0, 0)
    return mk(o, h, low, c, v)


def test_stale_matches_reference_and_cases():
    cols = series()
    got = run("stale", cols, min_run_hours=6 * M15 / 3_600_000)   # min_run = 6 bars
    ref = tf_ref(cols["open"], cols["high"], cols["low"], cols["close"], cols["volume"], 6)
    assert np.array_equal(got, ref)
    n = len(got)
    assert got[n - 9:].all() and got[23:31].sum() >= 8 and not got[:13].any()
    assert not got[10:13].any()                       # short flat run kept
    assert not got[n - 9 - 2:n - 9 - 1].any()         # volume>0 flat bar before the last real trade not stale


def test_stale_default_and_short_tail():
    assert StaleDefault().min_run_hours == 168.0
    cols = series()
    # tail of 9 < 672 bars: nothing stale with the default 168 h
    assert not run("stale", cols).any()
    # a coin whose every bar is flat zero volume: all stale once long enough
    z = mk(np.ones(700), np.ones(700), np.ones(700), np.ones(700), np.zeros(700))
    assert run("stale", z).all()
    assert len(run("stale", mk([], [], [], [], []))) == 0


def StaleDefault():  # noqa: N802
    from nig_timenet_torch.data.store.qc.stale import StaleParams
    return StaleParams()


def test_stale_min_run_floor_is_two():
    cols = mk([1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0])
    assert run("stale", cols, base_ms=3_600_000 * 1000, min_run_hours=1.0).all()  # ceil -> 1 -> floored to 2


# ---- the other checks ----
def test_bad_ohlc_and_volume():
    cols = mk(o=[10, 10, 10, 10, 0, np.nan], h=[11, 9, 11, 11, 1, 11], low=[9, 9, 10.5, 9, 0, 9],
              c=[10, 10, 10, 10, 0, 10], v=[1, 1, -1, np.nan, 0, 1])
    assert run("bad_ohlc", cols).tolist() == [False, True, True, False, True, True]
    assert run("bad_volume", cols).tolist() == [False, False, True, True, False, False]


def test_grid_checks():
    ts = np.array([0, M15, 2 * M15 + 5, 4 * M15, 5 * M15], dtype="int64")
    cols = mk([1] * 5, [1] * 5, [1] * 5, [1] * 5, [1] * 5, ts=ts)
    assert run("off_grid", cols).tolist() == [False, False, True, False, False]
    assert run("after_gap", cols).tolist() == [False, False, True, True, False]


# ---- csv_files ----
def csv_source(root):
    return SOURCES.resolve({"name": "csv_files", "params": {"root": str(root)}})


def test_csv_files_reads_fetch_format_and_old_format(tmp_path):
    d = tmp_path / "candles"
    d.mkdir()
    rows = [[T0 + i * M15, "x", 1 + i, 2 + i, 0.5 + i, 1.5 + i, 10 + i, 100 + i, 7 + i, 3 + i, 30 + i]
            for i in (2, 0, 1, 1)]
    with gzip.open(d / "AAA.csv.gz", "wt", newline="") as f:
        f.write(",".join(CSV_HEADER) + "\n")
        for r in rows:
            f.write(",".join(map(str, r)) + "\n")
    comp, p = csv_source(tmp_path)
    out = comp.fn(p, "AAA")
    assert out["ts"].dtype == np.int64   # rows come back as in the file: not sorted, not de-duplicated
    assert out["ts"].tolist() == [T0 + 2 * M15, T0, T0 + M15, T0 + M15]
    assert out["close"].tolist() == [3.5, 1.5, 2.5, 2.5]
    assert set(out) == (set(CSV_HEADER) - {"datetime_utc", "timestamp"}) | {"ts"}
    pd.DataFrame({"datetime_utc": ["2025-01-01 00:00:00", "2025-01-01 00:15:00"], "open": [1, 2], "high": [2, 3],
                  "low": [0.5, 1], "close": [1.5, 2.5]}).to_csv(d / "OLD.csv", index=False)
    old = comp.fn(p, "OLD")                 # plain .csv found; no volume column -> zeros
    t0 = int((pd.Timestamp("2025-01-01", tz="UTC") - EPOCH) // pd.Timedelta(milliseconds=1))
    assert old["ts"].tolist() == [t0, t0 + M15] and old["volume"].tolist() == [0.0, 0.0] and "trades" not in old
    pd.DataFrame({"a": [1]}).to_csv(d / "BAD.csv", index=False)
    with pytest.raises(ValueError):
        comp.fn(p, "BAD")
    with pytest.raises(FileNotFoundError):
        comp.fn(p, "NOPE")
