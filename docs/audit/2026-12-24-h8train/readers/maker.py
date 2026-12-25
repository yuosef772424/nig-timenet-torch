"""H8TRAIN at 0.02 % a side (the owner's question, no rule). ``maker.py ROOT RUNS MASTER_RUNS``"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[4] / "lab" / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_h8 as H  # noqa: E402
import xs_h8_read as Q  # noqa: E402

root, rows = sys.argv[1], {}
m4 = H.bars(root)
m, uni = H.grid(m4, root)
late, _ = H.grid(m4, root, late=True)
w = Q.books(E.seeds(Path(sys.argv[2]), uni, "master", (2,))[0], m, uni)


def add(name: str, net: pd.Series) -> None:
    v = {n: round(net.loc[s].mean() * 100, 3) for n, s in H.SPANS.items()}
    rows[name] = {**v, **{k: round(x, 2) for k, x in E.line(net.loc[H.SPANS["FOUR YEARS"]]).items()}}


for n in ("8 h", "band", "120 h"):
    for cost in (0.0002, 0.0004, 0.0005):
        add(f"{n}, {cost * 100:.2f} % a side", H.daily(B.pnl(w[n], m, cost))["net"])
    add(f"{n}, 0.02 %, traded 4 h later", H.daily(B.pnl(w[n], late, 0.0002))["net"])
d = X.load(root)
u = X.universe(d)
k = B.weights(E.mean_rank(E.seeds(Path(sys.argv[3]), u)), d, u)
for cost in (0.0008, 0.0002):
    add(f"daily MASTER, {cost * 100:.2f} % a side", B.pnl(k, d, cost)["net"])
print(pd.DataFrame(rows).T.to_string())
