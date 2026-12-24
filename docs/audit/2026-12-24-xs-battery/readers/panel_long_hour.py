"""The account of ``panel_long_audit.py`` with the entry and the exit one, two and three hours late (Binance 1 h futures candles).
``python panel_long_hour.py ROOT RUNS OUT``."""
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import panel_long_audit as P

H, URL = P.H, "https://data.binance.vision/data/futures/um/monthly/klines/{0}/1h/{0}-1h-{1}.zip"


def month(a: tuple[str, str]) -> pd.Series | None:
    for _ in range(3):
        try:
            raw = urlopen(URL.format(*a), timeout=20).read()
            break
        except HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            continue
    else:
        raise SystemExit(f"not fetched: {a}")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        t = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 4], names=range(12), low_memory=False)
    t = t[pd.to_numeric(t[0], errors="coerce").notna()].astype(float)
    return pd.Series(t[4].to_numpy(), pd.to_datetime(t[0].astype("int64"), unit="ms") + pd.Timedelta("1h"), name=a[0])


def main() -> None:
    f = {s: P.book(f"walk {s}") for s in (0, 1)}
    coins = sorted(f[0]["coin"].astype(str).unique())
    jobs = [(c, str(p)) for c in coins for p in pd.period_range("2023-01", "2026-06", freq="M")]
    with ThreadPoolExecutor(48) as ex:
        got = [x for x in ex.map(month, jobs) if x is not None]
    px = pd.concat([pd.concat([x for x in got if x.name == c]) for c in coins if any(x.name == c for x in got)], axis=1,
                   keys=[c for c in coins if any(x.name == c for x in got)]).sort_index()
    px = px[~px.index.duplicated()].resample("1h").last()
    print("coin months", len(got), "of", len(jobs))
    for s, b in f.items():
        b["time"], b["coin"] = pd.to_datetime(b["time"]), b["coin"].astype(str)
        pick = b.pivot(index="time", columns="coin", values="side").sort_index()
        fund, rows = P.funding(list(pick.columns), pick.index), {}
        for late in (0, 1, 2, 3):
            r = pd.Series(H.at(px.shift(-8 - late) / px.shift(-late) - 1, b["time"], b["coin"]))
            m = b.assign(v=r).pivot(index="time", columns="coin", values="v").reindex_like(pick)
            rows[f"{late} h late"] = P.line(P.run(pick.eq(1) / pick.shape[1], m.fillna(0.0) - fund)) | \
                {"price known": np.isfinite(r).mean()}
        print(f"seed {s}\n" + pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main()
