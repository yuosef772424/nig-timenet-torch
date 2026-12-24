"""Owner's question 2026-12-24: the profit of a trade with the market left in (a coin that rises 3 % counts 3 %).
``python per_trade_raw.py ROOT SCORES.npz``. Information, no rule. HELD: price five days later over the entry price, less 1.
DAILY: the daily moves added up, as the book earns them (per_trade.py uses these, over the basket)."""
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
rng = np.random.default_rng(0)
sig["RANDOM"] = pd.DataFrame(rng.random(uni.shape), uni.index, uni.columns).where(uni)
span = {n: (uni.index >= s.start) & (uni.index <= s.stop) for n, s in W.SPANS.items()}
last = m["px"].ffill(limit=W.H)                                    # a coin that stops trading is closed at its last price
held = (last.shift(-W.H) / m["px"] - 1).to_numpy()
daily = sum(k.ret.shift(-i).fillna(0.0) for i in range(W.H)).to_numpy()
u = uni.to_numpy() & np.isfinite(held)


def line(name: str, side: np.ndarray, r: np.ndarray, when: np.ndarray) -> None:
    d, j = np.nonzero(side * when[:, None] * u)
    q = side[d, j]
    gross = 100 * q * r[d, j]
    net = gross - 100 * q * k.f_fund[d, j] - 100 * W.FEE
    g = np.stack([np.bincount(d, net, len(u)), np.bincount(d, minlength=len(u))], axis=1)[when]
    i = W.boot(g)
    lo, hi = np.quantile(g[i, 0].sum(1) / g[i, 1].sum(1), [0.025, 0.975])
    f = lambda x: f"{x.mean():+.3f}" if len(x) else "   -  "  # noqa: E731
    print(f"{name:34s} trades {len(d):7d}  before {gross.mean():+.3f}  NET {net.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  hit {100 * (net > 0).mean():.1f} %"
          f"  long {f(net[q > 0])}  short {f(net[q < 0])}")


for kind, r in (("HELD", held), ("DAILY", daily)):
    print(f"\n{kind}, % of the trade, after 0.16 % and funding; CI95 from blocks of 10 days")
    for n, s in sig.items():
        p = s.where(uni).rank(axis=1, pct=True).to_numpy()
        for what, share in (("traded 10 % a side", 0.1), ("ALL coins", 0.5)):
            line(f"{n} {what}", np.where(p > 1 - share, 1, np.where(p <= share, -1, 0)), r, span["four years"])
    line("buy every coin every day", np.ones(u.shape, int), r, span["four years"])
print("\nHELD by half")
for n in ("MASTER", "OWNMSE"):
    p = sig[n].where(uni).rank(axis=1, pct=True).to_numpy()
    for h in ("2022-24", "2024-26"):
        for what, share in (("traded", 0.1), ("ALL", 0.5)):
            line(f"{n} {what} {h}", np.where(p > 1 - share, 1, np.where(p <= share, -1, 0)), held, span[h])
for h in ("2022-24", "2024-26"):
    line(f"buy every coin {h}", np.ones(u.shape, int), held, span[h])
