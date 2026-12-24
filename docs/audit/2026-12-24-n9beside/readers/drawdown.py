"""After the reading of N9BESIDE, information only: where the drawdown grew, and the same book at the daily book's risk.
``python drawdown.py ROOT SIGNAL.csv LONGTRAIN_RUNS`` from the repo root."""
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = ["lab/n9", "lab/xs"]
import beside as N  # noqa: E402

m = N.X.load(sys.argv[1])
uni = N.X.universe(m)
held = uni.div(uni.sum(axis=1), axis=0).fillna(0.0)
raw = pd.read_csv(sys.argv[2], index_col=0, parse_dates=True)
e = (N.exposure(raw["m18_s2"], uni.index) + N.exposure(raw["m18_s3"], uni.index)) / 2
w = N.B.weights(N.E.mean_rank(N.E.seeds(Path(sys.argv[3]), uni, "direct158mse", (0, 1, 2, 3, 4, 5))), m, uni)
a, b = (N.B.pnl(v, m)["net"].loc[N.SPAN] for v in (w, w + held.mul(e * N.SIZE, axis=0)))
for name, x in (("daily", a), ("with", b), ("with, scaled to the daily book's risk", b * a.std() / b.std())):
    q = (1 + x).cumprod()
    d = 1 - q / q.cummax()
    low = d.idxmax()
    print(name, "max DD", round(d.max() * 100, 2), "from", q.loc[:low].idxmax().date(), "to", low.date(), "sd a day",
          round(x.std() * 100, 3), "worst day", round(x.min() * 100, 2))
add = (b - a).groupby((b - a).index.to_period("Q")).sum() * 100
print("what the timer adds by quarter", {str(k): round(float(v), 1) for k, v in add.items()})
