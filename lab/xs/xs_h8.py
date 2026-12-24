"""Round H8 (docs/audit/2026-12-24-h8/PREREGISTERED.md): 4 h candles, a decision every 8 h, the return of the next 8 h.
``python lab/xs/xs_h8.py ROOT [--late] [--five-days] [--save FILE]`` = the gate on the CPU: a ridge's profit before
and after cost; ``--save``: only its forecasts.

Row ``t`` (00:00, 08:00, 16:00 UTC) holds what was known at ``t``: the 158 features on the 4 h candles that closed by
then. It is traded at the open of the candle that starts at ``t``; ``late=True``: one candle later, a hard check. The
universe is the daily one of xs_data.py, as known at the last midnight."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_run as R  # noqa: E402

BAR, STEP = pd.Timedelta(hours=4), pd.Timedelta(hours=8)
PARTS = 8
WINDOW = 180                                                       # 60 days of 8 h rows, as the daily book


def bars(root: str) -> dict[str, pd.DataFrame]:
    """The 4 h candles as matrices, indexed by their CLOSE time; an empty candle is a missing one."""
    cols = {}
    for p in sorted((Path(root) / "raw4h").glob("*.parquet")):
        if p.stem not in X.NOT_COINS:
            d = pd.read_parquet(p)
            d.index = pd.to_datetime(d["t"].astype("int64"), unit="ms") + BAR
            d = d[(d["qv"] > 0) & (d.index <= X.HOLDOUT)]
            if len(d):                                             # a coin listed later has no row here
                cols[p.stem] = d
    index = pd.date_range(min(d.index[0] for d in cols.values()).normalize() + BAR, X.HOLDOUT, freq=BAR)
    m = {k: pd.DataFrame({c: d[k] for c, d in cols.items()}).reindex(index).astype(np.float64)
         for k in ("o", "h", "l", "c", "qv")}
    m["vwap"] = (m["h"] + m["l"] + m["c"]) / 3
    return m


def grid(m4: dict, root: str, late: bool = False) -> tuple[dict, pd.DataFrame]:
    """The matrices of the book on the 8 h rows, and the universe."""
    rows = m4["c"].index[m4["c"].index.hour % 8 == 0]
    rows = rows[rows < X.HOLDOUT]
    lag = BAR if late else pd.Timedelta(0)
    m = {"c": m4["c"].reindex(rows), "qv": m4["qv"].rolling(2).sum().reindex(rows)}
    m["px"] = m4["o"].reindex(rows + lag + BAR).set_axis(rows)     # the candle that starts at t closes at t + 4 h
    fund = {}
    for c in m["c"].columns:
        p = Path(root) / "fund" / f"{c}.parquet"
        if p.exists():
            f = pd.read_parquet(p)
            t = pd.to_datetime(f["calc_time"].astype("int64"), unit="ms").dt.round("h") - lag
            t = (t - pd.Timedelta(hours=1)).dt.floor("8h")        # paid at t + 8 h belongs to row t, paid at t not
            fund[c] = f["last_funding_rate"].astype(float).groupby(t.to_numpy()).sum()
    m["fund"] = pd.DataFrame(fund).reindex(index=rows, columns=m["c"].columns).fillna(0.0)
    day = X.universe(X.load(root)).reindex(columns=m["c"].columns)
    uni = day.reindex(rows.floor("D")).set_axis(rows).fillna(False).astype(bool) & m["c"].notna() & m["px"].notna()
    return m, uni


def label(m: dict, uni: pd.DataFrame, rows: int = 1) -> pd.DataFrame:
    return (m["px"].shift(-rows) / m["px"] - 1).where(uni)


def prepare(root: str, late: bool = False):
    """As xs_run.prepare, on the 8 h rows. A few coins at a time: all of them on all 4 h rows need 14 GB."""
    m4 = bars(root)
    m, uni = grid(m4, root, late)
    at, coins, x = m4["c"].index.get_indexer(uni.index), np.array_split(np.arange(uni.shape[1]), PARTS), None
    for k in coins:
        f = X.alpha158({n: v.iloc[:, k] for n, v in m4.items()})
        if x is None:
            names, x = list(f), np.empty((*uni.shape, len(f)), np.float32)
        for j, n in enumerate(names):
            x[:, k, j] = f.pop(n).to_numpy(np.float32)[at]
    x[~np.isfinite(x)] = np.nan
    return m, uni, names, x, label(m, uni)


def cached(root: str):
    """``prepare``, made once: the features stay on the disk, so that two trainings share them."""
    f, g = Path(root) / "h8_x.npy", Path(root) / "h8_rest.pkl"
    if not g.exists():
        m, uni, names, x, y = prepare(root)
        np.save(f, x)
        pd.to_pickle((m, uni, names, y), g)
    m, uni, names, y = pd.read_pickle(g)
    return m, uni, names, np.load(f, mmap_mode="r"), y


def daily(p: pd.DataFrame) -> pd.DataFrame:
    return p.groupby(p.index.floor("D")).sum()


def table(sig: pd.DataFrame, m: dict, uni: pd.DataFrame, span: slice, hold: int, cost: float = B.COST) -> dict:
    """Per cent of capital a day."""
    p = daily(B.pnl(B.weights(sig, m, uni, hold=hold, window=WINDOW), m, cost)).loc[span]
    x = p["net"].to_numpy()
    lo, hi = B.block_ci(x)
    q = p["net"].groupby(p.index.to_period("Q")).sum()
    eq = (1 + p["net"]).cumprod()
    return {"gross": p["gross"].mean() * 100, "fund": p["fund"].mean() * 100, "cost": p["cost"].mean() * 100,
            "net": x.mean() * 100, "lo": lo * 100, "hi": hi * 100, "sr_year": x.mean() / x.std() * 365 ** 0.5,
            "maxdd": (1 - eq / eq.cummax()).max() * 100, "q": int((q > 0).sum())}


SPANS = {"2022-24": slice(*R.EARLY), "2024-26": slice(*R.JUDGED), "FOUR YEARS": slice(R.EARLY[0], R.JUDGED[1])}


def main() -> None:
    late, five = "--late" in sys.argv, "--five-days" in sys.argv
    m, uni, names, x, y = prepare(sys.argv[1], late)
    if five:                                                       # the same inputs, the target of the daily models
        y = label(m, uni, 15)
    print("rows", len(y), y.index[0], y.index[-1], "coins", y.shape[1], "coins a row",
          round(float(uni.loc[R.JUDGED[0]:].sum(axis=1).mean())), "features", len(names), flush=True)
    s = pd.DataFrame(R.ridge_signal(x, R.cs_z(y), uni, y.index), y.index, y.columns)
    if "--save" in sys.argv:
        s.astype(np.float32).to_pickle(sys.argv[sys.argv.index("--save") + 1])
        return
    ic = B.rank_ic(s, y)
    for n, span in SPANS.items():
        t = pd.DataFrame({f"held {8 * h} h": table(s, m, uni, span, h) for h in (1, 3, 6, 15)}).T
        print(f"\n{n}  rank IC {ic.loc[span].mean():.4f}")
        print(t.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)


if __name__ == "__main__":
    main()
