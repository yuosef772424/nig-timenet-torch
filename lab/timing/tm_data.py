"""TIMING-L data: 4 h candles of every unsealed USDT perpetual -> the monthly basket, market inputs, coin windows,
labels.

Row T of every matrix is known at time T (the close of the bar that opened at T - 4 h). A decision at T is traded at
``px[T]``, the open of the bar that starts at T. Standalone, as ``lab/xs``. ``python lab/timing/tm_data.py ROOT``
writes ROOT/timing.pkl."""

import pickle
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HOLDOUT = pd.Timestamp("2026-07-01")  # closed (O-6): cut before anything is computed
BAR, N_COINS, MIN_AGE = pd.Timedelta(hours=4), 30, 60
HORIZONS, WINDOW = (2, 3, 6), 32
NOT_COINS = {
    "USDCUSDT",
    "BTCDOMUSDT",
    "COPPERUSDT",
    "DEFIUSDT",
    "FOOTBALLUSDT",
    "BLUEBIRDUSDT",
}  # indices, metals, a stable
FIELDS = ("o", "h", "l", "c", "qv", "tbq", "n")


def load(root: str, end: pd.Timestamp = HOLDOUT) -> dict[str, pd.DataFrame]:
    def one(p: Path):
        d = pd.read_parquet(p)
        d.index = pd.to_datetime(d["t"].astype("int64"), unit="ms")
        return p.stem, d[(d["qv"] > 0) & (d.index < end)]

    files = sorted(p for p in (Path(root) / "raw4h").glob("*.parquet") if p.stem not in NOT_COINS)
    with ThreadPoolExecutor(4) as ex:
        coins = {c: d for c, d in ex.map(one, files) if len(d) > 180}
    grid = pd.date_range("2020-01-01", end - BAR, freq=BAR)  # bar OPEN times
    m = {k: pd.DataFrame({c: d[k] for c, d in coins.items()}).reindex(grid) for k in FIELDS}
    m["px"] = m["o"].copy()  # the open of the bar that starts at T: traded, never an input
    for k in FIELDS:  # known one bar later
        m[k] = m[k].shift(1)
    fund = {}
    for c in coins:
        p = Path(root) / "fund" / f"{c}.parquet"
        if p.exists():
            f = pd.read_parquet(p)
            t = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms").dt.round("h")
            fund[c] = f["last_funding_rate"].astype(float).groupby(t.dt.ceil("4h").to_numpy()).sum()
    m["fund"] = pd.DataFrame(fund).reindex(
        index=grid, columns=m["c"].columns
    )  # row T: paid in (T - 4 h, T], NaN if none
    return m


def basket(m: dict) -> pd.DataFrame:
    """Member mask: chosen at the first bar of each month from what was known then, kept for the month."""
    c, day = m["c"], pd.Timedelta(days=1)
    qd = m["qv"].rolling(6).sum()
    daily = qd[qd.index.hour == 0]
    med = daily.rolling(30, min_periods=20).median()
    r = np.log(c).diff().abs()
    opened = r.index - BAR
    we = pd.Series(opened.day_of_week.isin([5, 6]), r.index)
    ratio = (
        r[we].rolling(156, min_periods=60).mean().reindex(r.index).ffill()
        / r[~we].rolling(390, min_periods=180).mean().reindex(r.index).ffill()
    )
    age = c.notna().cumsum() >= MIN_AGE * 6
    out = pd.DataFrame(False, c.index, c.columns)
    months = pd.Series(c.index, c.index).groupby(c.index.to_period("M")).first()
    ends = [*months.iloc[1:], c.index[-1] + BAR]
    for t, e in zip(months, ends, strict=True):
        if t not in med.index or t - day < c.index[0]:
            continue
        ok = age.loc[t] & c.loc[t].notna() & (ratio.loc[t] > 0.45)
        top = med.loc[t].where(ok).dropna().nlargest(N_COINS).index
        out.loc[(out.index >= t) & (out.index < e), top] = True
    return out


def weights(m: dict, mem: pd.DataFrame) -> pd.DataFrame:
    live = mem & m["c"].notna() & m["px"].notna()
    return live.div(live.sum(axis=1).clip(lower=1), axis=0).astype(float)


def inputs(m: dict, mem: pd.DataFrame) -> pd.DataFrame:
    c, lr = m["c"], np.log(m["c"]).diff()
    b = mem & c.notna()
    mk = lr.where(b).mean(axis=1)
    ser = {"mkt": mk, "btc": lr["BTCUSDT"], "eth": lr["ETHUSDT"]}
    f = {}
    for name, r in ser.items():
        vol = r.ewm(halflife=180, min_periods=120).std()
        for k in (1, 2, 3, 6, 18, 42, 180):
            f[f"{name}_r{k}"] = r.rolling(k).sum() / (vol * k**0.5)
        f[f"{name}_vr"] = np.log(r.rolling(6).std() / vol)
        f[f"{name}_vr42"] = np.log(r.rolling(42).std() / vol)
        level = r.fillna(0).cumsum()
        for k in (42, 180, 540):
            f[f"{name}_dd{k}"] = (level - level.rolling(k, min_periods=k // 3).max()) / (vol * k**0.5)
    for k in (6, 42):
        f[f"alt_btc{k}"] = f[f"mkt_r{k}"] - f[f"btc_r{k}"]
        s = lr.rolling(k).sum().where(b)
        f[f"up{k}"] = (s > 0).where(b).astype(float).mean(axis=1) - 0.5
        f[f"disp{k}"] = np.log(s.std(axis=1)).pipe(lambda x: x - x.rolling(540, min_periods=120).mean())
        dn = mk.clip(upper=0).pow(2).rolling(k).sum()
        f[f"dnshare{k}"] = dn / mk.pow(2).rolling(k).sum() - 0.5
    ma = c.rolling(120, min_periods=60).mean()
    f["above_ma"] = (c > ma).where(b).astype(float).mean(axis=1) - 0.5
    qv, tb = m["qv"].where(b).sum(axis=1), m["tbq"].where(b).sum(axis=1)
    f["turn1"] = np.log(qv / qv.rolling(180, min_periods=60).mean())
    f["turn6"] = np.log(qv.rolling(6).sum() / qv.rolling(180, min_periods=60).sum() * 30)
    for k in (1, 6, 42):
        f[f"taker{k}"] = tb.rolling(k).sum() / qv.rolling(k).sum() - 0.5
    rng = ((m["c"] - m["l"]) / (m["h"] - m["l"]).replace(0, np.nan)).where(b).mean(axis=1) - 0.5
    f["clv1"], f["clv6"] = rng, rng.rolling(6).mean()
    day_fund = m["fund"].fillna(0).rolling(6).sum().where(b)  # paid in the last 24 h
    fu = day_fund.mean(axis=1)
    f["fund1d"], f["fund7d"] = fu, fu.rolling(42).mean()
    f["fund_chg"], f["fund_disp"] = fu - f["fund7d"], day_fund.std(axis=1)
    hour, dow = c.index.hour, c.index.day_of_week + c.index.hour / 24
    for k in (1, 2):
        f[f"h_s{k}"], f[f"h_c{k}"] = np.sin(2 * np.pi * k * hour / 24), np.cos(2 * np.pi * k * hour / 24)
    f["w_s"], f["w_c"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    return pd.DataFrame({k: pd.Series(np.asarray(v), c.index) for k, v in f.items()}).replace([np.inf, -np.inf], np.nan)


def bar_return(m: dict, w: pd.DataFrame) -> pd.DataFrame:
    """Per coin, row T: the simple return from px[T] to px[T + 1]; a coin that stops trading earns 0 from then on."""
    return (m["px"].shift(-1) / m["px"] - 1).where(w > 0).fillna(0.0)


def labels(ret: pd.Series, mkt_vol: pd.Series) -> pd.DataFrame:
    lr = np.log1p(ret)
    return pd.DataFrame({h: lr.rolling(h).sum().shift(-(h - 1)) / (mkt_vol * h**0.5) for h in HORIZONS})


def coin_windows(m: dict, mem: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(T, slot, channel) per-bar channels of the basket's coins; the window over time is cut by the trainer. A slot is a
    coin of that row's month, so its 32 past bars are that coin's own (``idx`` holds the coin column of each slot)."""
    lr, b = np.log(m["c"]).diff(), mem & m["c"].notna()
    vol = lr.ewm(halflife=180, min_periods=60).std()
    q = m["qv"]
    ch = [
        lr / vol,
        np.log(m["h"] / m["l"]) / vol,
        (m["tbq"] / q - 0.5) * 5,
        np.log(q / q.rolling(180, min_periods=60).mean()),
        m["fund"].fillna(0).rolling(2).sum() * 1000,
    ]
    x = np.stack(
        [np.nan_to_num(v.to_numpy(np.float32), nan=0.0, posinf=0.0, neginf=0.0).clip(-6, 6) for v in ch], axis=-1
    )
    idx = np.full((len(b), N_COINS), -1, np.int32)
    for i, row in enumerate(b.to_numpy()):
        j = np.flatnonzero(row)
        idx[i, : len(j)] = j
    return x, idx


def build(root: str, end: pd.Timestamp = HOLDOUT, m: dict | None = None) -> dict:
    m = load(root, end) if m is None else m
    mem = basket(m)
    keep = mem.any() | mem.columns.isin(["BTCUSDT", "ETHUSDT"])
    m, mem = {k: v.loc[:, keep] for k, v in m.items()}, mem.loc[:, keep]
    w = weights(m, mem)
    r = bar_return(m, w)
    mkt = (w * r).sum(axis=1)
    x = inputs(m, mem)
    mk_vol = np.log(m["c"]).diff().where(mem).mean(axis=1).ewm(halflife=180, min_periods=120).std()
    seq, idx = coin_windows(m, mem)
    fund_next = m["fund"].shift(-1).fillna(0.0)  # row T: paid by a long held from px[T] to px[T + 1]
    btc = (m["px"]["BTCUSDT"].shift(-1) / m["px"]["BTCUSDT"] - 1).fillna(0.0)
    return {
        "x": x,
        "y": labels(mkt, mk_vol),
        "w": w,
        "ret": r,
        "fund": fund_next,
        "mkt": mkt,
        "btc": btc,
        "btc_fund": fund_next["BTCUSDT"],
        "vol": mk_vol,
        "seq": seq,
        "idx": idx,
    }


if __name__ == "__main__":
    d = build(sys.argv[1])
    with open(Path(sys.argv[1]) / "timing.pkl", "wb") as fh:
        pickle.dump(d, fh)
    n = (d["w"] > 0).sum(axis=1)
    print(
        "rows",
        len(d["x"]),
        d["x"].index[0],
        "..",
        d["x"].index[-1],
        "| inputs",
        d["x"].shape[1],
        "| coins ever",
        d["w"].shape[1],
    )
    print("basket size by year:", n.groupby(n.index.year).median().to_dict())
    print(
        "share of missing inputs by year:",
        d["x"].isna().mean(axis=1).groupby(d["x"].index.year).mean().round(4).to_dict(),
    )
