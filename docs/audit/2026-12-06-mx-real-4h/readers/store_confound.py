"""Round W128's store confound (PREREGISTERED.md "Round W128"): the share of X values that differ by more than 1e-3
between a window-32 Y365 rebuild from the feature store and y365_23_path5, per feature, on the rows both share
(the same coin and last-bar time). Information only.
Usage: store_confound.py STORE_BUILT_ART REFERENCE_ART"""
import sys

import numpy as np
import pandas as pd

from nig_timenet_torch.data_io import npy_dir


def keyed(path):
    d = npy_dir.load(path, mmap=True)
    rows = [(b["name"], i) for b in d["asset_bounds"] for i in range(b["start"], b["end"])]
    ts = np.asarray(d["last_candles"][:, 3]).astype("int64")
    idx = pd.MultiIndex.from_tuples([(n, ts[i]) for n, i in rows])
    return d, pd.Series([i for _, i in rows], index=idx)


a, ka = keyed(sys.argv[1])
b, kb = keyed(sys.argv[2])
both = ka.index.intersection(kb.index)
print(f"rows: store {len(ka)}, reference {len(kb)}, shared {len(both)}")
pick = np.sort(np.random.default_rng(0).choice(len(both), min(20000, len(both)), replace=False))
ia, ib = ka[both].to_numpy()[pick], kb[both].to_numpy()[pick]
xa, xb = np.asarray(a["X_4h"])[ia], np.asarray(b["X_4h"])[ib]
assert a["feature_order"] == b["feature_order"], (a["feature_order"], b["feature_order"])
for j, f in enumerate(a["feature_order"]):
    d = np.abs(xa[:, :, j] - xb[:, :, j])
    print(f"  {f:20s} share |diff| > 1e-3: {np.mean(d > 1e-3):.3f}   median |diff| {np.median(d):.2e}")
print(f"all features: {np.mean(np.abs(xa - xb) > 1e-3):.3f}")
