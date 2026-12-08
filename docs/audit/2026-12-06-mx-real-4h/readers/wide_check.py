"""Round 10 data check: does the wide build reproduce the 23-coin artifact on the 23 coins? For each coin of the old
artifact, the rows of the same (coin, time) in the new one: the share found, the largest |difference| of y_close_reg
and of every channel of the last bar. Same source and settings should give the same values, up to the cross-asset
channels (breadth, MOM_ORTH_NATR), which now see 120 coins.
Usage: wide_check.py OLD_ARTIFACT NEW_ARTIFACT"""
import sys

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import TS_COL
from nig_timenet_torch.data_io import npy_dir


def frame(path):
    d = npy_dir.load(path, mmap=True)
    rows = []
    for b in d["asset_bounds"]:
        rows.append(pd.DataFrame({"coin": b["name"], "i": np.arange(b["start"], b["end"])}))
    f = pd.concat(rows, ignore_index=True)
    f["t"] = np.asarray(d["last_candles"])[:, TS_COL].astype("int64")
    return d, f


old, fo = frame(sys.argv[1])
new, fn = frame(sys.argv[2])
names = list(old["feature_order"])
assert names == list(new["feature_order"]), (names, new["feature_order"])
print(f"old rows {len(fo)} coins {fo.coin.nunique()} | new rows {len(fn)} coins {fn.coin.nunique()}")
m = fo.merge(fn, on=["coin", "t"], suffixes=("_o", "_n"))
print(f"old rows found in new: {len(m) / len(fo):.4f}")
io, inew = m["i_o"].to_numpy(), m["i_n"].to_numpy()
order = np.argsort(io)
io, inew = io[order], inew[order]
yo, yn = np.asarray(old["y_close_reg"])[io], np.asarray(new["y_close_reg"])[inew]
print(f"y_close_reg max |diff| {np.nanmax(np.abs(yo - yn)):.2e}")
xo, xn = np.asarray(old["X_4h"])[io, -1, :], np.asarray(new["X_4h"])[inew, -1, :]
for j, n in enumerate(names):
    dlt = np.abs(xo[:, j] - xn[:, j])
    print(f"  {n:20s} max |diff| {np.nanmax(dlt):.2e}  share > 1e-3 {np.mean(dlt > 1e-3):.3f}")
