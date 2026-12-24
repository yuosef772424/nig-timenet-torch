"""4 h candles and funding of every UNSEALED USDT perpetual in Binance's public archive, delisted ones included.
``python lab/xs/xs_fetch.py ROOT`` writes ROOT/raw4h and ROOT/fund; a second call fetches only what is missing.
``--sealed``: the sealed coins too. Only for an exam the owner has agreed to, and into a ROOT of its own."""
import collections
import io
import json
import re
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
import requests

LIST = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILES = "https://data.binance.vision/"
KLINES, FUNDING = "data/futures/um/monthly/klines/", "data/futures/um/monthly/fundingRate/"
HOLDOUT = Path(__file__).parents[2] / "src/nig_timenet_torch/data/resources/holdout.json"
COLS = ["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tbv", "tbq", "x"]
ZIP = r"<Key>([^<]*\.zip)</Key>"


def session() -> requests.Session:
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=5))
    return s


def listing(s: requests.Session, prefix: str, tag: str) -> list[str]:
    out, marker = [], ""
    while True:
        r = s.get(LIST, params={"delimiter": "/", "prefix": prefix, "marker": marker}, timeout=60)
        r.raise_for_status()
        out += re.findall(tag, r.text)
        more = re.search(r"<NextMarker>([^<]*)</NextMarker>", r.text)
        if not more:
            return out
        marker = more.group(1)


def coin(s: requests.Session, root: Path, c: str) -> str:
    done = root / "raw4h" / f"{c}.parquet"
    if done.exists():
        return "have"

    def grab(k: str) -> bytes:
        r = s.get(FILES + k, timeout=60)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        return z.read(z.namelist()[0])

    bars = []
    for k in listing(s, f"{KLINES}{c}/4h/", ZIP):
        raw = grab(k)
        d = pd.read_csv(io.BytesIO(raw), header=0 if raw[:4] == b"open" else None, names=COLS)
        bars.append(d[["t", "o", "h", "l", "c", "qv", "n", "tbq"]].astype(float))
    if not bars:
        return "none"
    fund = [pd.read_csv(io.BytesIO(grab(k))) for k in listing(s, f"{FUNDING}{c}/", ZIP)]
    if fund:
        pd.concat(fund).to_parquet(root / "fund" / f"{c}.parquet")
    pd.concat(bars).drop_duplicates("t").sort_values("t").to_parquet(done)
    return "ok"


def work(job: tuple[Path, list[str]]) -> list[tuple[str, str]]:
    root, coins = job
    s = session()

    def safe(c: str) -> tuple[str, str]:
        try:
            return c, coin(s, root, c)
        except Exception as e:  # noqa: BLE001 - one coin's failure is printed and retried by the next call
            return c, f"ERR {e!r}"[:120]

    with ThreadPoolExecutor(24) as ex:
        return list(ex.map(safe, coins))


def main() -> int:
    root, opened = Path(sys.argv[1]), sys.argv[2:] == ["--sealed"]
    for d in ("raw4h", "fund"):
        (root / d).mkdir(parents=True, exist_ok=True)
    sealed = set(json.loads(HOLDOUT.read_text())["sealed"])
    names = listing(session(), KLINES, f"<Prefix>{KLINES}([^/<]+)/</Prefix>")
    usdt = [c for c in names if re.fullmatch(r"[A-Z0-9]+USDT", c)]
    free = [c for c in usdt if c not in sealed or opened]
    print(len(usdt), "USDT perpetuals,",
          len(usdt) - len(free), "sealed ones left out,", len(free), "to fetch", flush=True)
    with Pool(4) as p:
        got = sum(p.map(work, [(root, free[i::4]) for i in range(4)]), [])
    bad = [x for x in got if x[1].startswith("ERR")]
    print(collections.Counter(x[1][:4] for x in got), bad[:8])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
