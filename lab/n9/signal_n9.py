"""The raw exposures of Round N9 in one small file: a row a 4 h bar (the close of its candle), a column an arm and seed.
``python signal_n9.py NEW_RUNS OUT.csv`` beside read_n9.py."""
import sys
from pathlib import Path

import pandas as pd
import read_n9 as N

runs, col = Path(sys.argv[1]), {}
for arm in ("m2", "m18"):
    for s in (2, 3):
        part = []
        for k in range(7):
            v, t = (pd.read_parquet(runs / arm / f"s{s}" / f"{k}_{p}.parquet") for p in ("val", "test"))
            part.append(N.breadth(v, t.assign(time=pd.to_datetime(t["timestamp"]).dt.tz_localize(None) + N.STEP)))
        col[f"{arm}_s{s}"] = pd.concat(part)
pd.DataFrame(col).sort_index().round(6).to_csv(sys.argv[2])
