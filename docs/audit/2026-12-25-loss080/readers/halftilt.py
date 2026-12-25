"""Round LOSS080, amendment 2, HALFTILT (after the fact, information): ``python -W ignore .../halftilt.py CACHE.pkl RUNS MANY_DIR``."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers", "docs/audit/2026-12-25-loss080/readers"]
import bad_read as Q  # noqa: E402
import tilt_read as T  # noqa: E402

c = pd.read_pickle(sys.argv[1])
uni, days = c["uni"], c["buy"].index
gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
z, mid, _ = T.runs_of(Path(sys.argv[2]), "manyabs", 24, uni)
up = sum((v.gt(k, axis=0).where(v.notna())).mean(axis=1) for v, k in zip(z, mid, strict=True)).loc[days] / len(z)
many, rows = Q.scores(sys.argv[3], uni)[0].loc[days], {}
for k in (0, 0.25, 0.5, 1):
    x = T.book(many, 0.5 + k * (up - 0.5), gain, ok, risk).dropna()
    fifth = [x.iloc[i::5] for i in range(5)]                       # trades of five days that do not overlap
    rows[k] = {"net": x.mean(), **{h: x.loc[s].mean() for h, s in Q.HALVES.items()}, "from 2025-07": x.loc["2025-07-01":].mean(), "spread": x.std(),
               "Sharpe": np.mean([v.mean() / v.std() * 73**0.5 for v in fifth]), "days lost %": 100 * (x < 0).mean(), "longest": Q.in_runs(x)[1],
               "worst run": Q.runs(x)["sum"].min(), "worst fall, one trade a five days": max((v.cumsum().cummax() - v.cumsum()).max() for v in fifth)}
print(pd.DataFrame(rows).T.rename_axis("k").round(2).to_string())
