"""csv_files: one coin's base bars from the downloader's CSV file (`<root>/<raw_dir>/<name>.csv.gz`).

PURPOSE:  Source `csv_files`: reads the downloader's CSV (numeric `timestamp` = open time in UTC ms) and older
          datetime-only files; returns ts int64 ms + the RAW_COLUMNS present as float64, unsorted and not de-duplicated.
TAGS:     source, csv files, downloaded candles, gz, raw bars, timestamp ms, SOURCES registry, component
PITFALLS: a missing file raises FileNotFoundError (the name tried with and without .gz); a missing `volume` column
          becomes 0.0 (as `_clean` does), missing price columns raise ValueError; optional columns that the file does
          not have are simply absent from the dict (the build fills NaN); rows with an unparsable time are dropped.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import OHLCV_COLUMNS
from nig_timenet_torch.data.sources import read_candles
from nig_timenet_torch.data.store.sources import RAW_COLUMNS, SOURCES

_TIME_COLUMNS = ("timestamp", "datetime_utc", "open_time", "time", "date")
_EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


@dataclass(frozen=True)
class CsvFilesParams:
    root: str
    raw_dir: str = "candles"
    pattern: str = "{name}.csv.gz"


def _find(p: CsvFilesParams, name: str) -> Path:
    path = Path(p.root) / p.raw_dir / p.pattern.format(name=name)
    if path.exists():
        return path
    alt = path.with_name(path.name[:-3] if path.name.endswith(".gz") else path.name + ".gz")
    if alt.exists():
        return alt
    raise FileNotFoundError(f"[{name}] candle file not found: {path} (also tried {alt.name})")


def _ts_ms(df: pd.DataFrame, name: str) -> np.ndarray:
    col = next((c for c in _TIME_COLUMNS if c in df.columns), None)
    if col is None:
        raise ValueError(f"[{name}] no time column ({'/'.join(_TIME_COLUMNS)}); columns: {list(df.columns)}")
    s = df[col]
    if pd.api.types.is_numeric_dtype(s):   # numeric = epoch ms (the downloader's `timestamp`)
        return s.to_numpy(dtype="int64")
    t = pd.to_datetime(s, utc=True, errors="coerce")
    return ((t - _EPOCH) // pd.Timedelta(milliseconds=1)).to_numpy(dtype="float64")


@SOURCES.register("csv_files", params=CsvFilesParams,
                  description="one coin's bars from <root>/<raw_dir>/<name>.csv.gz as written by data.fetch")
def csv_files(p: CsvFilesParams, name: str) -> dict:
    df = read_candles(_find(p, name))
    df.columns = [str(c).lower() for c in df.columns]
    ts = _ts_ms(df, name)
    missing = [c for c in OHLCV_COLUMNS[:4] if c not in df.columns]
    if missing:
        raise ValueError(f"[{name}] missing price columns {missing}; columns: {list(df.columns)}")
    if "volume" not in df.columns:
        df["volume"] = 0.0
    keep = ~np.isnan(ts) if ts.dtype.kind == "f" else np.ones(len(ts), dtype=bool)
    out = {"ts": ts[keep].astype("int64")}
    for c in RAW_COLUMNS[1:]:
        if c in df.columns:
            out[c] = df[c].to_numpy(dtype="float64")[keep]
    return out
