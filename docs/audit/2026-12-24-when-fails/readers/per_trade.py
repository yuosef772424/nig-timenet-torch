"""Owner's question 2026-12-24: the mean profit of a trade, for the traded tenth a side and for EVERY coin of every day
(long above the middle of the day's score, short below). ``python per_trade.py ROOT SCORES.npz``. Information, no rule."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import whenfails as W  # noqa: E402

m = W.X.load(sys.argv[1])
uni = W.X.universe(m)
k, (sig, _) = W.Market(m, uni), W.load_scores(sys.argv[2], uni)
sig = {n: s for n, s in sig.items() if n != "DIRECTW"}
sig["RANDOM"] = pd.DataFrame(np.random.default_rng(0).random(uni.shape), uni.index, uni.columns).where(uni)
four = (uni.index >= W.SPANS["four years"].start) & (uni.index <= W.SPANS["four years"].stop)
print("equal weight to every trade, 5-day hold, return over the basket, % of the trade; CI95 from blocks of days")
for n, s in sig.items():
    r = s.where(uni).rank(axis=1, pct=True).to_numpy()
    for name, share in (("traded: 10 % a side", 0.1), ("20 % a side", 0.2), ("30 % a side", 0.3), ("ALL coins", 0.5)):
        side = np.where(r > 1 - share, 1, np.where(r <= share, -1, 0)) * four[:, None]
        d, j = np.nonzero(side)
        q = side[d, j]
        gross = 100 * q * k.f_over[d, j]
        net = gross - 100 * q * k.f_fund[d, j] - 100 * W.FEE
        g = pd.DataFrame({"d": d, "net": net}).groupby("d")["net"].agg(["sum", "size"]).to_numpy()
        i = W.boot(g)
        lo, hi = np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [0.025, 0.975])
        print(f"{n:10s}{name:20s} trades {len(d):7d}  before cost {gross.mean():+.3f}  NET {net.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"
              f"  median {np.median(net):+.3f}  hit {100 * (net > 0).mean():.1f} %  long {net[q > 0].mean():+.3f}  short {net[q < 0].mean():+.3f}"
              f"  mean win {net[net > 0].mean():+.2f}  mean loss {net[net <= 0].mean():+.2f}")
