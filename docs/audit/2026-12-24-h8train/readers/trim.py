"""H8TRAIN without its ends (the owner's question, no rule). ``trim.py ROOT RUNS MASTER_RUNS``
1. by the SCORE: the best and the worst 5 % of the coins of a moment are left out, the next 10 % a side are held.
2. by the RESULT, known only afterwards: without the best and the worst 5 % of the days, and of the single positions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[4] / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402

root, rows, four = sys.argv[1], {}, H.SPANS["FOUR YEARS"]


def add(name: str, w: pd.DataFrame, m: dict, cost: float, day) -> None:
    p = day(B.pnl(w, m, cost))
    net = p["net"].loc[four] * 100
    lo, hi = net.quantile([0.05, 0.95])
    ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0) - m["fund"]
    one = (w * ret).loc[four].to_numpy().ravel()
    one = one[w.loc[four].to_numpy().ravel() != 0]
    a, b = np.quantile(one, [0.05, 0.95])
    days, fee = len(net), p["cost"].loc[four].mean() * 100
    rows[name] = {"gross": p["gross"].loc[four].mean() * 100, "cost": fee, "net": net.mean(),
                  **{n: p["net"].loc[s].mean() * 100 for n, s in list(H.SPANS.items())[:2]},
                  "sharpe": net.mean() / net.std() * 365 ** 0.5, "net, days cut": net[(net > lo) & (net < hi)].mean(),
                  "best 5 % days": net[net >= hi].sum() / days, "worst 5 % days": net[net <= lo].sum() / days,
                  "positions cut": one[(one > a) & (one < b)].sum() / days * 100 + 0.9 * fee}


m4 = H.bars(root)
m, uni = H.grid(m4, root)
s = E.seeds(Path(sys.argv[2]), uni, "master", (2,))[0]
d = X.load(root)
u = X.universe(d)
k = E.mean_rank(E.seeds(Path(sys.argv[3]), u))
for ends in ("all", "ends out"):
    r = s if ends == "all" else s.where((s > 0.05) & (s <= 0.95))
    share = 0.10 if ends == "all" else 0.10 / 0.90                 # as many coins held as before
    for way, o in (("8 h", {"hold": 1}), ("band", {"hold": 1, "stay": 0.3})):
        w = B.weights(r, m, uni, share=share, window=H.WINDOW, **o)
        for cost in (0.0008, 0.0002):
            add(f"{way}, {ends}, {cost * 100:.2f} %", w, m, cost, H.daily)
    t = k.rank(axis=1, pct=True)
    w = B.weights(t if ends == "all" else t.where((t > 0.05) & (t <= 0.95)), d, u, share=share)
    for cost in (0.0008, 0.0002):
        add(f"daily MASTER, {ends}, {cost * 100:.2f} %", w, d, cost, lambda p: p)
print(pd.DataFrame(rows).T.round(3).to_string())
