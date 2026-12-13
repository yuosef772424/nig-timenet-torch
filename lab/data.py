"""Lab data: the 23 coins' 1 h candles -> 4 h bars -> causal features and forward targets, one panel (time x coin).
Standalone: no import from the package. ``time`` is the decision close (the 4 h bar's close, UTC); every feature uses
candles up to ``time``; every target uses candles after it."""
import glob
import os

import numpy as np
import pandas as pd

RAW = "/content/drive/MyDrive/crypto/feature_store/raw_1h/Large_Caps"
CACHE = "/content/lab_cache/panel.parquet"
BAR = pd.Timedelta(hours=4)
HORIZONS = (1, 5, 20)


def bars_4h(path: str) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True).dt.tz_localize(None)
    d = d.set_index("timestamp").sort_index()
    g = d.resample("4h", origin="epoch", label="left", closed="left")
    b = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                      "close": g["close"].last(), "volume": g["volume"].sum(), "n": g["close"].count()})
    b = b[b["n"] == 4].drop(columns="n")
    b.index = b.index + BAR                      # index = the bar's close = the decision time
    return b


def coin_features(b: pd.DataFrame) -> pd.DataFrame:
    c, h, lo, o, v = b["close"], b["high"], b["low"], b["open"], b["volume"]
    lr = np.log(c).diff()
    f = pd.DataFrame(index=b.index)
    for k in range(1, 7):
        f[f"r{k}"] = lr.shift(k - 1)                                     # the return of bar t-k+1
    for n in (6, 18, 42, 180):
        f[f"m{n}"] = np.log(c / c.shift(n))                              # momentum over n bars
    tr = pd.concat([h - lo, (h - c.shift()).abs(), (lo - c.shift()).abs()], axis=1).max(axis=1)
    f["rng"] = (h - lo) / c
    f["natr14"] = tr.rolling(14).mean() / c
    f["ewr6"] = ((h - lo) / c).ewm(halflife=6).mean()
    f["vol42"] = lr.rolling(42).std()
    f["vz"] = np.log(v / v.rolling(180).mean())
    f["dhi"] = np.log(c / h.rolling(180).max())
    f["dlo"] = np.log(c / lo.rolling(180).min())
    span = (h - lo).replace(0, np.nan)
    f["body"] = (c - o) / span
    f["uwick"] = (h - np.maximum(c, o)) / span
    f["lwick"] = (np.minimum(c, o) - lo) / span
    for hz in HORIZONS:
        f[f"fwd{hz}"] = np.log(c.shift(-hz) / c)                         # target: close t -> close t+hz
    f["close"] = c
    return f


def build(raw: str = RAW, cache: str = CACHE) -> pd.DataFrame:
    if os.path.exists(cache):
        return pd.read_parquet(cache)
    parts = []
    for p in sorted(glob.glob(f"{raw}/*USDT.parquet")):
        f = coin_features(bars_4h(p))
        f["coin"] = os.path.basename(p).replace(".parquet", "")
        parts.append(f)
    d = pd.concat(parts).rename_axis("time").reset_index().replace([np.inf, -np.inf], np.nan)
    feats = [x for x in d.columns if x not in ("time", "coin", "close") and not x.startswith("fwd")]
    g = d.groupby("time")
    for x in feats:                                                      # cross-sectional rank in (0, 1]
        d[f"{x}_cs"] = g[x].rank(pct=True)
    d["mkt_r1"] = g["r1"].transform("mean")
    d["mkt_m6"] = g["m6"].transform("mean")
    btc = d[d["coin"] == "BTCUSDT"].set_index("time")["m6"]
    d["btc_m6"] = d["time"].map(btc)
    d["n_coins"] = g["coin"].transform("count")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    d.to_parquet(cache)
    return d


def feature_columns(d: pd.DataFrame, which: str = "all") -> list[str]:
    base = [x for x in d.columns if x not in ("time", "coin", "close", "n_coins") and not x.startswith("fwd")]
    if which == "raw":
        return [x for x in base if not x.endswith("_cs")]
    if which == "cs":
        return [x for x in base if x.endswith("_cs")]
    return base


def target(d: pd.DataFrame, kind: str, h: int) -> pd.Series:
    """ret: the timestamp-centred forward log return; rank: its cross-sectional rank - 0.5; vol: ret / natr14;
    sign: 1 if the centred return > 0."""
    y = d[f"fwd{h}"]
    yc = y - y.groupby(d["time"]).transform("mean")
    if kind == "ret":
        return yc
    if kind == "rank":
        return yc.groupby(d["time"]).rank(pct=True) - 0.5
    if kind == "vol":
        return (yc / (d["natr14"] * np.sqrt(h))).replace([np.inf, -np.inf], np.nan)
    if kind == "sign":
        return (yc > 0).astype(float).where(yc.notna())
    raise ValueError(kind)
