"""Round WHENFAILS: the worst and best trades by name, and money less the random books (information, no rule).
``python samples.py ROOT SCORES.npz CACHE`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import whenfails as W  # noqa: E402

m = W.X.load(sys.argv[1])
uni = W.X.universe(m)
k = W.Market(m, uni)
p = pd.read_pickle(sys.argv[3])
four, risk = W.SPANS["four years"], p["risk"]
rng = np.random.default_rng(0)
ran = [W.trades(W.B.weights(pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni), m, uni, hold=1), k) for _ in range(20)]
ran = sum(W.day_sum(t, "net_gross", four, uni.index) for t in ran) * 100 / 20
rr = {s: pd.DataFrame(risk[s]).where(uni.to_numpy()).rank(axis=1, pct=True).to_numpy() for s in risk}
tr = {}
for n in ("MASTER", "OWNMSE", "DIRECT158"):
    t = p["res"][n]["trades"].set_index("date").loc[four].reset_index()
    t["coin"], t["cost"] = uni.columns[t["j"]], 100 * t["w"] * t["net_gross"]
    t["risk"] = np.where(t["side"] > 0, rr["down"][t["d"], t["j"]], rr["up"][t["d"], t["j"]])
    tr[n] = t
    for h, s in W.SPANS.items():
        d = (W.day_sum(p["res"][n]["trades"], "net_gross", s, uni.index) * 100 - ran.loc[s]).to_numpy()
        lo, hi = W.ci95(d)
        print(f"{n:10s} {h:10s} money less RANDOM {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
for n, t in tr.items():
    # one event = a coin and a side whose holds overlap; its cost is the sum of its trades, in % of capital
    t = t.sort_values(["coin", "side", "date"])
    new = (t.groupby(["coin", "side"])["date"].diff().dt.days.fillna(99) > 5).cumsum()
    e = t.groupby(new).agg(coin=("coin", "first"), side=("side", "first"), start=("date", "min"), days=("date", "size"),
                           cost=("cost", "sum"), worst=("net_gross", "min"), best=("net_gross", "max"), risk=("risk", "mean"))
    w, g = e.nsmallest(12, "cost"), e.nlargest(6, "cost")
    lost = e.loc[e["cost"] < 0, "cost"].sum()
    print(f"\n{n}: {len(e)} events, net {e['cost'].sum():+.0f} % of capital; the 1 % worst events hold "
          f"{100 * e['cost'].nsmallest(len(e) // 100).sum() / lost:.0f} % of the losses; "
          f"shorts among the 100 worst: {(e.nsmallest(100, 'cost')['side'] < 0).sum()}; mean risk rank of the 100 worst "
          f"{e.nsmallest(100, 'cost')['risk'].mean():.2f}, of all {e['risk'].mean():.2f}")
    print(pd.concat([w, g]).round(2).to_string(index=False))
key = {n: set(zip(t["d"], t["j"], t["side"], strict=True)) for n, t in tr.items()}
bad = {n: set(zip(*(t.nsmallest(500, "cost")[c] for c in ("d", "j", "side")), strict=True)) for n, t in tr.items()}
print("\nshare of a model's trades also taken by MASTER, and of its 500 worst trades also among MASTER's 500 worst:")
for n in ("OWNMSE", "DIRECT158"):
    print(f"  {n}: {100 * len(key[n] & key['MASTER']) / len(key[n]):.0f} %, {100 * len(bad[n] & bad['MASTER']) / 500:.0f} %")
