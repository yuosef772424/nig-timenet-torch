"""CAUSAL check: replace every candle and funding payment after CUT by noise; no input, weight or window up to CUT may
move."""

import sys

import numpy as np
import pandas as pd
import tm_data as D

CUT = pd.Timestamp("2023-05-17 08:00")

m = D.load(sys.argv[1])
rng = np.random.default_rng(0)
broken = {}
for k, v in m.items():
    v = v.copy()
    late = (
        v.index > CUT if k != "px" else v.index > CUT + D.BAR
    )  # px[CUT] is traded at CUT, px[CUT + 1 bar] is its label
    v[late] = v[late] * rng.uniform(0.5, 1.5, v[late].shape)
    broken[k] = v
a, b = D.build("", m=m), D.build("", m=broken)
old = a["x"].index <= CUT
cols = a["w"].columns.intersection(b["w"].columns)
name = lambda d: np.append(d["w"].columns.to_numpy(), "")[d["idx"][old]]  # noqa: E731 - the kept coin columns may differ
print(
    "rows",
    int(old.sum()),
    "| inputs move:",
    float((a["x"][old] - b["x"][old]).abs().max().max()),
    "| weights move:",
    float((a["w"].loc[old, cols] - b["w"].loc[old, cols]).abs().max().max()),
    "| slots differ:",
    int((name(a) != name(b)).sum()),
)
ca, cb = (list(d["w"].columns) for d in (a, b))
same = [c for c in ca if c in cb]
print(
    "windows move:",
    float(np.abs(a["seq"][old][:, [ca.index(c) for c in same]] - b["seq"][old][:, [cb.index(c) for c in same]]).max()),
    "| later inputs do move:",
    float((a["x"][~old] - b["x"][~old]).abs().max().max()) > 0,
)
