"""Information (owner 2026-12-24: do the buys lose by nature?): PICK's buys and sells apart, in the raw and against the basket
of all judged coins over the same five days, 2022-07-01 .. 2026-06-25. ``python sides.py ROOT SCORES.npz CACHE``.
% of capital, after cost and funding; the basket is the mean of the judged coins without cost."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[2] / "2026-12-24-entry-filters" / "readers"), "lab/xs"]
import entry_filters as E  # noqa: E402
import xs_pick as K  # noqa: E402

B, X, W, Z = E.B, E.X, E.W, E.Z
root = Path(sys.argv[1])
m = X.load(str(root))
uni = X.universe(m)
sig = W.load_scores(sys.argv[2], uni)[0]["MASTER"]
cut = Z.filtered(B.weights(sig, m, uni, hold=1), pd.read_pickle(sys.argv[3])["risk"]["up"])[0]
e = K.entries(cut, cut, m, pd.Timestamp("2022-07-01"))
t = K.results(e[e["day"] <= "2026-06-20"], m, root)[1]
t = t[t["whole"]].copy()
basket = X.label(m, uni).mean(axis=1)
t["pay"], t["market"] = t["w"].abs() * t["net"] * 100, t["w"] * t["day"].map(basket) * 100
t["side"], t["year"] = np.where(t["w"] > 0, "buy", "sell"), (t["day"] - pd.Timestamp("2022-07-01")).dt.days // 365.25
g = t.groupby(["year", "side"])[["pay", "market"]].sum().unstack()
b = basket.loc["2022-07-01":"2026-06-20"]
print("year from July | buys raw | sells raw | buys less basket | sells less basket | mean 5-day move of the basket")
for y, r in g.iterrows():
    k = b[(b.index - pd.Timestamp("2022-07-01")).days // 365.25 == y]
    print(f"{2022 + int(y)} | " + " | ".join(f"{v:+.1f}" for v in (r["pay", "buy"], r["pay", "sell"], r["pay", "buy"] - r["market", "buy"],
          r["pay", "sell"] - r["market", "sell"])) + f" | {100 * k.mean():+.2f} %")
q = t.assign(q=t["day"].dt.to_period("Q")).groupby(["q", "side"])[["pay", "market"]].sum().unstack()
mk = b.groupby(b.index.to_period("Q")).mean()
q = q[q.index <= "2026Q2"]
buy, over = q["pay", "buy"], q["pay", "buy"] - q["market", "buy"]
up = mk.reindex(q.index) > 0
print(f"quarters {len(q)}: buys gain in {(buy > 0).sum()}, beat the basket in {(over > 0).sum()}; "
      f"basket up {up.sum()}: buys gain in {(buy[up] > 0).sum()}; basket down {(~up).sum()}: buys gain in {(buy[~up] > 0).sum()}")
w = t.groupby("side")["net"].agg(["size", "mean", lambda v: (v > 0).mean()])
print((w * [1, 100, 100]).round(2).to_string())
