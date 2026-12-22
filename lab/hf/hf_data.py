"""HF1 data: 5 m candles on one (time x coin) grid -> causal hourly features and forward labels.

Index convention: a decision at grid index ``i`` happens at the OPEN time of candle ``i``. Features read
candles ``< i`` only; prices traded after the decision are candles ``>= i``. Standalone: no import from the package."""
from pathlib import Path

import numpy as np
import pandas as pd

COINS = [c + "USDT" for c in ("BTC ETH BNB SOL XRP ADA AVAX DOT DOGE TRX LINK LTC ATOM UNI ICP ETC FIL APT XLM INJ "
                              "NEAR XMR OP").split()]
HOLDOUT = pd.Timestamp("2026-07-01")
HOUR = 12                                   # 5 m candles in an hour
HORIZONS = {"15m": 3, "1h": 12, "4h": 48, "12h": 144}
FIELDS = ("o", "h", "l", "c", "qv", "tbq", "n")


def load_grid(raw: str) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Every coin on one 5 m grid (float64, NaN before a coin's listing and inside a hole)."""
    frames = {}
    for coin in COINS:
        d = pd.concat([pd.read_parquet(p) for p in sorted(Path(raw).glob(f"{coin}-*.parquet"))])
        frames[coin] = d.drop_duplicates("t").set_index("t").sort_index()
    lo, hi = min(d.index[0] for d in frames.values()), max(d.index[-1] for d in frames.values())
    grid = np.arange(lo, hi + 1, 300_000.0)
    out = {f: np.column_stack([frames[c][f].reindex(grid).to_numpy() for c in COINS]) for f in FIELDS}
    return pd.DatetimeIndex(pd.to_datetime(grid.astype("int64"), unit="ms")), out


def _roll(x: np.ndarray, n: int, how: str) -> np.ndarray:
    r = pd.DataFrame(x).rolling(n, min_periods=n)
    return getattr(r, how)().to_numpy()


def _centre(x: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return x - np.nanmean(x, axis=1, keepdims=True)


def _rank(x: np.ndarray) -> np.ndarray:
    return pd.DataFrame(x).rank(axis=1, pct=True).to_numpy() - 0.5


def features(times: pd.DatetimeIndex, g: dict[str, np.ndarray], at: np.ndarray) -> tuple[dict, np.ndarray]:
    """(name -> array [len(at), coins]), and sigma = the sd of a 5 m log return over the trailing 24 h. The full-grid
    series end at candle k; a decision at i reads row i - 1."""
    k = at - 1
    o, h, lo, c, qv, tbq, n = (g[f] for f in FIELDS)
    lc = np.log(c)
    r = np.vstack([np.full((1, c.shape[1]), np.nan), np.diff(lc, axis=0)])
    sig = _roll(r, 288, "std")
    f: dict[str, np.ndarray] = {}
    for name, w in (("5m", 1), ("15m", 3), ("30m", 6), ("1h", 12), ("2h", 24), ("4h", 48), ("8h", 96), ("24h", 288),
                    ("72h", 864)):
        m = (lc[k] - lc[k - w]) / (sig[k] * np.sqrt(w))
        f["rel_" + name] = _centre(m)
        if w in (12, 48, 288):
            f["rk_" + name] = _rank(m)
            f["mkt_" + name] = np.repeat(np.nanmean(m, axis=1, keepdims=True), m.shape[1], 1)
            f["btc_" + name] = np.repeat(m[:, :1], m.shape[1], 1)
            f["disp_" + name] = np.repeat(np.nanstd(m, axis=1, keepdims=True), m.shape[1], 1)
    day_qv = _roll(qv, 288, "mean")
    for name, w in (("15m", 3), ("1h", 12), ("4h", 48), ("24h", 288)):
        sq, st = _roll(qv, w, "sum")[k], _roll(tbq, w, "sum")[k]
        with np.errstate(all="ignore"):
            f["flow_" + name] = 2 * st / sq - 1                                    # taker buys minus taker sells
            f["volu_" + name] = np.log(sq / w / day_qv[k]) if w < 288 else np.log(day_qv[k])
        f["rflow_" + name] = _centre(f["flow_" + name])
        hi, low = _roll(h, w, "max")[k], _roll(lo, w, "min")[k]
        with np.errstate(all="ignore"):
            f["pos_" + name] = (c[k] - low) / (hi - low) - 0.5
            f["vwap_" + name] = (lc[k] - np.log((_roll(qv * (h + lo + c) / 3, w, "sum")[k]) / sq)) / sig[k]
    f["sig"] = np.log(sig[k])
    f["sig_1h"] = np.log(_roll(r, 12, "std")[k] / sig[k])
    f["sig_7d"] = np.log(sig[k] / _roll(r, 2016, "std")[k])
    with np.errstate(all="ignore"):
        f["size_1h"] = np.log((_roll(qv, 12, "sum") / _roll(n, 12, "sum"))[k] / (day_qv / _roll(n, 288, "mean"))[k])
    t = times[at]
    f["hour"] = np.repeat(t.hour.to_numpy()[:, None].astype(float), c.shape[1], 1)
    f["dow"] = np.repeat(t.day_of_week.to_numpy()[:, None].astype(float), c.shape[1], 1)
    return f, sig[k]


def label(g: dict[str, np.ndarray], at: np.ndarray, sigma: np.ndarray, bars: int) -> np.ndarray:
    """Direction label: the move from the open one candle AFTER the decision (no bounce) to the open ``bars`` later,
    against the basket, in sigma units, clipped at 4."""
    o = g["o"]
    end = np.minimum(at + 1 + bars, len(o) - 1)
    y = np.log(o[end] / o[np.minimum(at + 1, len(o) - 1)])
    y[at + 1 + bars >= len(o)] = np.nan
    return np.clip(_centre(y) / (sigma * np.sqrt(bars)), -4, 4)


def decisions(times: pd.DatetimeIndex, warm: int = 2100) -> np.ndarray:
    """Grid indices of the full hours, after the longest look-back."""
    i = np.arange(len(times))
    return i[(times.minute == 0) & (i >= warm)]
