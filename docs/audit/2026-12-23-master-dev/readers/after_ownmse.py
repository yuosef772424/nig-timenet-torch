"""After OWNMSE was read: single seeds, legs, best epochs, quarters and coins (for the note, no rule).
``python after_ownmse.py ROOT PARENT_RUNS CHILD_RUNS MASTER_RUNS`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402

m = X.load(sys.argv[1])
uni = X.universe(m)
sig = {"PARENT": E.seeds(Path(sys.argv[2]), uni, "direct158", (0, 1, 2)),
       "CHILD": E.seeds(Path(sys.argv[3]), uni, "direct158mse", (0, 1, 2)), "MASTER": E.seeds(Path(sys.argv[4]), uni)}
ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
over = ret.sub(ret.where(uni).mean(axis=1), axis=0)
y, four, late = X.label(m, uni), J.SPANS["four years"], J.SPANS["2024-26"]
net, w = {}, {}
for k, v in sig.items():
    s = E.mean_rank(v)
    w[k] = B.weights(s, m, uni)
    net[k] = B.pnl(w[k], m)["net"] * 100
    singles = v.values() if isinstance(v, dict) else v
    one = [B.pnl(B.weights(x, m, uni), m)["net"].loc[four].mean() * 100 for x in singles]
    legs = [[(w[k] * over).where(w[k] * g > 0).sum(axis=1).loc[t].mean() * 100 for g in (1, -1)] for t in (four, late)]
    up = (ret.rolling(5).max().shift(-4) > 0.20) & uni
    rank = s.where(uni).rank(axis=1, pct=True).where(up).loc[late].stack().mean()
    print(f"{k:7s} net {net[k].loc[four].mean():+.3f} seeds", [round(float(x), 3) for x in one],
          "IC", round(float(B.rank_ic(s, y).loc[four].mean()), 4), "legs over basket long/short four years",
          np.round(legs[0], 3), "2024-26", np.round(legs[1], 3),
          "rank of coins that jump up, 2024-26", round(float(rank), 3))
q = pd.DataFrame({k: v.loc[four].groupby(v.loc[four].index.to_period("Q")).sum() for k, v in net.items()})
print(q.round(1).T.to_string())
c = ((w["CHILD"] * over).loc[four].sum() * 100).sort_values()
print("largest losers", c.head(6).round(1).to_dict(), "largest winners", c.tail(6).round(1).to_dict())
rows = [pd.read_json(p, typ="series") for p in Path(sys.argv[3]).rglob("*.json")]
if rows:
    print("best epoch", pd.Series([int(r["best_epoch"]) for r in rows]).value_counts().sort_index().to_dict())
