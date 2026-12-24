"""After LONGTRAIN was read: how alike are our model and MASTER? No rule; found after the fact.
``python likeness.py ROOT MASTER_RUNS LONGTRAIN_RUNS`` from the repository root."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402

m = X.load(sys.argv[1])
uni = X.universe(m)
sig = {"MASTER": E.mean_rank(E.seeds(Path(sys.argv[2]), uni)),
       "LONGTRAIN": E.mean_rank(E.seeds(Path(sys.argv[3]), uni, "direct158mse", (0, 1, 2)))}
net = {k: B.pnl(B.weights(v, m, uni), m)["net"] for k, v in sig.items()}
net["half and half"] = sum(net.values()) / 2
for name, span in J.SPANS.items():
    t = pd.DataFrame({k: E.line(v.loc[span]) for k, v in net.items()}).T
    print(f"\n{name}\n" + t.to_string(float_format=lambda v: f"{v:.3f}"))
four = J.SPANS["four years"]
print("\ndaily correlation", round(net["MASTER"].loc[four].corr(net["LONGTRAIN"].loc[four]), 3))
