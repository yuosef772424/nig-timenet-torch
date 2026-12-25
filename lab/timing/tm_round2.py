"""TIMING-L round 2 (exploratory, on read data): basket check, guard, recent training. ``tm_round2.py ROOT``."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tm_book as B
import tm_read as R

root, ALL, LAST = Path(sys.argv[1]), (R.DEV[0], R.JUDGED[1]), "2025-07"
with open(root / "timing.pkl", "rb") as fh:
    d = pickle.load(fh)
half = lambda i: [f"{t.year}H{1 + (t.month > 6)}" for t in i]  # noqa: E731


def ens(tag: str) -> pd.Series:
    fc = [pd.read_parquet(root / f"fc_{a}{tag}.parquet")["2"] for a in ("ridge", "lgb", "set")]
    return sum(f / f.shift(1).rolling(B.YEAR, min_periods=180).std() for f in fc) / 3


def line(name: str, e: pd.Series) -> None:
    s, z = (B.stats(R.cut(B.account(e, d), span)) for span in (ALL, (LAST, ALL[1])))
    print(
        f"{name:26s} all: Sharpe {s['sharpe']:+.2f} day {s['day_%']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] CAGR {s['cagr_%']:+.0f} maxDD {s['maxdd_%']:.0f} "
        f"q {s['q_pos']}/{s['quarters']} expo {s['expo']:.2f} | from {LAST}: Sharpe {z['sharpe']:+.2f} day {z['day_%']:+.3f} expo {z['expo']:.2f}"
    )


f = ens("")
if len(sys.argv) < 3:
    raw = pd.read_parquet
    majors = [
        "BTCUSDT",
        "ETHUSDT",
        "BNBUSDT",
        "SOLUSDT",
        "XRPUSDT",
        "ADAUSDT",
        "DOGEUSDT",
        "LINKUSDT",
        "LTCUSDT",
        "AVAXUSDT",
    ]
    px = pd.DataFrame(
        {
            c: raw(root / "raw4h" / f"{c}.parquet")
            .assign(t=lambda x: pd.to_datetime(x.t.astype("int64"), unit="ms"))
            .set_index("t")["o"]
            for c in majors
        }
    ).reindex(d["mkt"].index)
    fwd = np.log(px.shift(-2) / px)
    on, h = B.signal(f, 0.2) == 1, pd.Series(half(f.index), f.index)
    ok = R.cut(f, ALL).index
    g = pd.DataFrame(
        {
            "f": f,
            "basket": np.log1p(d["mkt"]).rolling(2).sum().shift(-1),
            "majors": fwd.mean(axis=1),
            "btc": fwd["BTCUSDT"],
            "h": h,
            "on": on,
        }
    ).loc[ok]
    out = pd.DataFrame(
        {f"IC {k}": g.groupby("h").apply(lambda x, k=k: x.f.corr(x[k])) for k in ("basket", "majors", "btc")}
        | {f"signal % {k}": g[g.on].groupby("h")[k].mean() * 100 for k in ("basket", "majors", "btc")}
    )
    first = (d["ret"] != 0).idxmax()
    held = d["w"] > 0
    out["members seen < 1 y ago"] = [
        held.loc[ok][h.loc[ok] == k]
        .iloc[-1]
        .pipe(lambda m: ((ok[h.loc[ok] == k][-1] - first[m[m].index]).dt.days < 365).mean())
        for k in out.index
    ]
    print(out.round(3).to_string())
    sig, size = B.signal(f, 0.2), B.size(d)
    for tag, s in (("plain", sig), ("sized", sig * size)):
        e = B.exposure(s, 2)
        line(tag, R.cut(e, (str(f.index[0]), ALL[1])))
        for days in (60, 120, 180):
            line(f"{tag} guard {days} d", B.exposure(B.guard(s, 2, d, days), 2))
else:
    r = ens("_recent")
    for name, z in (("all data", f), ("recent", r)):
        print(
            name,
            "IC:",
            {
                k: round(R.cut(z, s).corr(R.cut(d["y"][2], s)), 3)
                for k, s in {"DEV": R.DEV, "2024-25H1": ("2024-01", "2025-06"), "2025H2-26H1": (LAST, ALL[1])}.items()
            },
        )
        line(name + " plain", B.exposure(B.signal(z, 0.2), 2))
        line(name + " sized", B.exposure(B.signal(z, 0.2) * B.size(d), 2))
