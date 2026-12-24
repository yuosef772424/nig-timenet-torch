"""What a real order pays: the mean price of the first 15 minutes and of the first hour after each 8 h decision, and the price one hour later, over the open at the
decision. Binance 15 min futures candles of the open coins in their universe months. ``python fill.py ROOT OUT.parquet``"""
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_data as X  # noqa: E402

URL = "https://data.binance.vision/data/futures/um/monthly/klines/{0}/15m/{0}-15m-{1}.zip"


def month(a: tuple[str, str]) -> pd.DataFrame | None:
    for _ in range(4):
        try:
            raw = urlopen(URL.format(*a), timeout=30).read()
            break
        except HTTPError as e:
            if e.code == 404:
                return None
        except OSError:
            continue
    else:
        return pd.DataFrame({"coin": [a[0]], "failed": [a[1]]})
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        t = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 4, 5, 7], names=range(12), low_memory=False)
    t = t[pd.to_numeric(t[0], errors="coerce").notna()].astype(float)
    t.index = pd.to_datetime(t[0].astype("int64"), unit="ms")
    first = t[t.index.hour.isin([0, 8, 16]) & (t.index.minute == 0)]
    h = t.groupby(t.index.floor("h"))[[5, 7]].sum().reindex(first.index)
    late = t[4].reindex(first.index + pd.Timedelta("45min")).to_numpy()
    f = pd.DataFrame({"coin": a[0], "open": first[1], "first 15 min": first[7] / first[5] / first[1], "first hour": h[7] / h[5] / first[1],
                      "1 h late": late / first[1]})
    return f.rename_axis("time").reset_index()


def many(jobs: list) -> list:
    with ThreadPoolExecutor(24) as ex:
        return [x for x in ex.map(month, jobs) if x is not None]


def main() -> None:
    u = X.universe(X.load(sys.argv[1])).loc["2022-06-25":"2026-06-30"]
    jobs = set()
    for c in u.columns[u.any()]:
        for p in u.index[u[c]].to_period("M").unique():
            jobs |= {(c, str(p)), (c, str(p + 1))}                 # a position is closed after the coin leaves
    jobs = sorted(j for j in jobs if j[1] <= "2026-06")
    print("coin months", len(jobs), flush=True)
    with ProcessPoolExecutor(6) as ex:
        got = [x for part in ex.map(many, [jobs[i::60] for i in range(60)]) for x in part]
    bad = [x for x in got if "failed" in x]
    f = pd.concat([x for x in got if "failed" not in x], ignore_index=True)
    f.to_parquet(Path(sys.argv[2]))
    print("found", len(got) - len(bad), "failed", len(bad), "rows", len(f))
    print(f[["first 15 min", "first hour", "1 h late"]].sub(1).abs().median().mul(100).round(3).to_dict(), "= median distance from the open, %")


if __name__ == "__main__":
    main()
