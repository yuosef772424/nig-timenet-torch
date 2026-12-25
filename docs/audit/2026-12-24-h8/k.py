"""K of the gate: the gross of daily MASTER (mean of four seeds) over that of the daily ridge, same book, four years.
``python docs/audit/2026-12-24-h8/k.py ROOT MASTER_RUNS`` from the repository root."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

m, uni, _, x, y = R.prepare(sys.argv[1], Path("."))
sig = {"MASTER": E.mean_rank(E.seeds(Path(sys.argv[2]), uni)),
       "RIDGE": pd.DataFrame(R.ridge_signal(x, R.cs_z(y), uni, y.index), y.index, y.columns)}
g = {}
for k, s in sig.items():
    p = B.pnl(B.weights(s, m, uni), m).loc[R.EARLY[0]:R.JUDGED[1]] * 100
    g[k] = p["gross"].mean()
    print(k, p.mean().round(4).to_dict(), "rank IC", round(float(B.rank_ic(s, y).loc[p.index].mean()), 4))
print("K", round(g["MASTER"] / g["RIDGE"], 3))
