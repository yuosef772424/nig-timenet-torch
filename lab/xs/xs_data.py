"""XS1 data: every unsealed USDT perpetual on one daily grid (built from 4 h candles) -> universe, features, label.

A decision is made at 00:00 UTC of day ``d`` from candles that closed by then (row ``d`` of every matrix here is known at
that moment). It is traded at the open of the candle that starts at 04:00 (``px``), so nothing is bought at a price the
decision was made on. Standalone: no import from the package."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HOLDOUT = pd.Timestamp("2026-07-01")
DAY, LAG = pd.Timedelta(days=1), pd.Timedelta(hours=4)
MIN_AGE, MIN_QV, HOLD = 90, 3e6, 5
NOT_COINS = {"USDCUSDT", "BTCDOMUSDT", "COPPERUSDT"}               # what the weekend rule below lets through


def _coin(path: Path) -> tuple[str, pd.DataFrame]:
    d = pd.read_parquet(path)
    d.index = pd.to_datetime(d["t"].astype("int64"), unit="ms")
    d = d[d["qv"] > 0]                                             # a delisted contract keeps printing empty candles
    g = d.resample("D")
    b = pd.DataFrame({"o": g["o"].first(), "h": g["h"].max(), "l": g["l"].min(), "c": g["c"].last(), "qv": g["qv"].sum(),
                      "tbq": g["tbq"].sum(), "n": g["n"].sum(), "bars": g["c"].count()})
    b = b.where(b["bars"] == 6)
    typ = (d["h"] + d["l"] + d["c"]) / 3
    b["vwap"] = d["qv"].resample("D").sum() / (d["qv"] / typ).resample("D").sum()
    b.index = b.index + DAY                                        # known at the next midnight
    b["px"] = d["o"].reindex(b.index + LAG).to_numpy()             # the price traded, four hours after the decision
    return path.stem, b


def load(root: str, holdout: bool = False) -> dict[str, pd.DataFrame]:
    files = sorted(p for p in (Path(root) / "raw4h").glob("*.parquet") if p.stem not in NOT_COINS)
    with ThreadPoolExecutor(4) as ex:
        coins = dict(ex.map(_coin, files))
    m = {k: pd.DataFrame({c: b[k] for c, b in coins.items()}) for k in ("o", "h", "l", "c", "qv", "tbq", "n", "vwap", "px")}
    days = pd.date_range(m["c"].index[0], m["c"].index[-1], freq="D")
    if not holdout:
        days = days[days < HOLDOUT]
    m = {k: v.reindex(days) for k, v in m.items()}
    fund = {}
    for c in m["c"].columns:
        p = Path(root) / "fund" / f"{c}.parquet"
        if p.exists():
            f = pd.read_parquet(p)
            t = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms").dt.round("h") - LAG   # paid from px to px
            fund[c] = f["last_funding_rate"].astype(float).groupby(t.dt.floor("D").to_numpy()).sum()
    m["fund"] = pd.DataFrame(fund).reindex(index=days, columns=m["c"].columns).fillna(0.0)   # row d: d 04:00 .. +24 h
    return m


def universe(m: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Tradable at each day, by what was known then: 90 days old, 30-day median turnover of 3 M$ a day, and alive on
    weekends like a crypto coin (stocks, funds and metals barely move when their exchange is closed)."""
    r = np.log(m["c"]).diff()
    we = pd.Series(r.index.day_of_week.isin([6, 0]), r.index)       # rows known on Sunday / Monday = Saturday / Sunday bars
    end = r[we].abs().reindex(r.index).rolling(90, min_periods=16).mean()
    week = r[~we].abs().reindex(r.index).rolling(90, min_periods=40).mean()
    crypto = end / week > 0.45
    liquid = m["qv"].rolling(30, min_periods=25).median() >= MIN_QV
    return (m["c"].notna().cumsum() >= MIN_AGE) & liquid & crypto & m["c"].notna()


def alpha158(m: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Microsoft Qlib's Alpha158 formulas (MIT licence), written on wide matrices; volume = dollar volume."""
    o, h, lo, c, v, w = (m[k] for k in ("o", "h", "l", "c", "qv", "vwap"))
    e, hi_oc, lo_oc = 1e-12, np.maximum(o, c), np.minimum(o, c)
    f = {"KMID": (c - o) / o, "KLEN": (h - lo) / o, "KMID2": (c - o) / (h - lo + e), "KUP": (h - hi_oc) / o,
         "KUP2": (h - hi_oc) / (h - lo + e), "KLOW": (lo_oc - lo) / o, "KLOW2": (lo_oc - lo) / (h - lo + e),
         "KSFT": (2 * c - h - lo) / o, "KSFT2": (2 * c - h - lo) / (h - lo + e),
         "OPEN0": o / c, "HIGH0": h / c, "LOW0": lo / c, "VWAP0": w / c}
    dc, dv = c.diff(), v.diff()
    ret, vret = c / c.shift(), v / v.shift()
    lv = np.log(v + 1)
    up, dn, vup, vdn = dc.clip(lower=0), (-dc).clip(lower=0), dv.clip(lower=0), (-dv).clip(lower=0)
    wabs = (ret - 1).abs() * v
    for d in (5, 10, 20, 30, 60):
        r = c.rolling(d)
        x = np.arange(d) - (d - 1) / 2
        sxx = (x ** 2).sum()
        t = pd.Series(np.arange(len(c), dtype=float), c.index)
        cov = c.mul(t, axis=0).rolling(d).sum() - r.sum().mul(t - (d - 1) / 2, axis=0)
        beta, var = cov / sxx, r.var(ddof=0) * d
        top, bot = h.rolling(d).max(), lo.rolling(d).min()
        n = str(d)
        f |= {"ROC" + n: c.shift(d) / c, "MA" + n: r.mean() / c, "STD" + n: r.std() / c, "BETA" + n: beta / c,
              "RSQR" + n: beta ** 2 * sxx / (var + e), "RESI" + n: (c - r.mean() - beta * (d - 1) / 2) / c,
              "MAX" + n: top / c, "MIN" + n: bot / c, "QTLU" + n: r.quantile(0.8) / c, "QTLD" + n: r.quantile(0.2) / c,
              "RANK" + n: r.rank(pct=True), "RSV" + n: (c - bot) / (top - bot + e)}
        imax = h.rolling(d).apply(np.argmax, raw=True, engine="cython") / d
        imin = lo.rolling(d).apply(np.argmin, raw=True, engine="cython") / d
        f |= {"IMAX" + n: imax, "IMIN" + n: imin, "IMXD" + n: imax - imin, "CORR" + n: r.corr(lv),
              "CORD" + n: ret.rolling(d).corr(np.log(vret + 1)), "CNTP" + n: (dc > 0).rolling(d).mean(),
              "CNTN" + n: (dc < 0).rolling(d).mean()}
        f["CNTD" + n] = f["CNTP" + n] - f["CNTN" + n]
        tot, vtot = dc.abs().rolling(d).sum() + e, dv.abs().rolling(d).sum() + e
        f |= {"SUMP" + n: up.rolling(d).sum() / tot, "SUMN" + n: dn.rolling(d).sum() / tot,
              "VMA" + n: v.rolling(d).mean() / (v + e), "VSTD" + n: v.rolling(d).std() / (v + e),
              "WVMA" + n: wabs.rolling(d).std() / (wabs.rolling(d).mean() + e),
              "VSUMP" + n: vup.rolling(d).sum() / vtot, "VSUMN" + n: vdn.rolling(d).sum() / vtot}
        f["SUMD" + n] = f["SUMP" + n] - f["SUMN" + n]
        f["VSUMD" + n] = f["VSUMP" + n] - f["VSUMN" + n]
    return f


def label(m: dict[str, pd.DataFrame], uni: pd.DataFrame, hold: int = HOLD) -> pd.DataFrame:
    """The return from the traded price to the traded price ``hold`` days later, inside the universe."""
    return (m["px"].shift(-hold) / m["px"] - 1).where(uni)
