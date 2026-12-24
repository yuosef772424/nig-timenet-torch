"""After CONF158 (no rule): how many of BASE's coins the surer half of the fifth holds. ``same_coins.py ROOT SCORES NPZ``"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[3] / "lab" / k) for k in ("direct", "xs")]
import conf158 as C  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402

m = X.load(sys.argv[1])
uni = X.universe(m)
six, z = E.seeds(Path(sys.argv[2]), uni, C.NAME, (0, 1, 2, 3, 4, 5)), np.load(sys.argv[3])
sig = E.mean_rank(six[:3])
pct = sig.rank(axis=1, pct=True)


def rank(a: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(a, uni.index, uni.columns).where(sig.notna()).rank(axis=1, pct=True)


sure = {h: sum(rank(z[f"{h}_{s}"] * (1 if h == "confidence" else -1)) for s in range(3)) / 3 for h in C.HEADS}
sure["agreement"] = rank(-np.std(np.stack([s.to_numpy() for s in six]), axis=0))
four = C.SPANS["four years"]
for h, s in sure.items():
    a = C.halves(sig, s)[0].loc[four]
    p = pct.loc[four]
    both = ((a == 1) & (p > 0.9)).sum().sum() + ((a == -1) & (p <= 0.1)).sum().sum()
    print(f"{h:11s} {both / (a.abs() == 1).sum().sum():.0%} of its coins are BASE's own (50 % = no relation)")
