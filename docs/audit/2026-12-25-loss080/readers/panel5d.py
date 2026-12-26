"""Round LOSS080, part F: ``python -W ignore .../panel5d.py NEW.parquet OLD.parquet``: the panel trained on five days against the recorded 8-hour one, both held five days.
NEW: time, coin, mu, y_ret (the next 30 bars), fold, seed, centre. OLD: ``panel_slim`` of part D."""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "docs/audit/2026-12-25-loss080/readers")
import panel_tilt as P  # noqa: E402  (reads NEW: its y, mu, mid, fold are the new run's)

old = pd.read_parquet(sys.argv[2])
old["coin"] = old["coin"].astype(str)
seeds = sorted(P.mu)
print("halves meet at", P.cut.date(), "| seeds", seeds)
new = P.read("trained on 5 days, held 5 days (decides)", P.mu, P.y, 120)
sig_new = sum(m.rank(axis=1, pct=True) for m in P.mu.values()) / len(P.mu)
P.mu = {s: g.pivot(index="time", columns="coin", values="mu").astype(np.float64).reindex(index=P.y.index, columns=P.y.columns) for s, g in old[old["seed"].isin(seeds)].groupby("seed")}
P.mid = {s: g.groupby("time")["centre"].first() for s, g in old[old["seed"].isin(seeds)].groupby("seed")}
P.read("control: trained on 8 hours, held 5 days", P.mu, P.y, 120)
sig_old = sum(m.rank(axis=1, pct=True) for m in P.mu.values()) / len(P.mu)
half = pd.Series(0.5, P.y.index)
a, b = P.book(sig_new, half, P.y), P.book(sig_old, half, P.y)


def ci(x: pd.Series, block: int = 120) -> str:
    v, rng = x.dropna().to_numpy(), np.random.default_rng(0)
    n = len(v)
    i = (rng.integers(0, n - block + 1, (4000, n // block + 1))[:, :, None] + np.arange(block)).reshape(4000, -1)[:, :n]
    lo, hi = np.quantile(v[i].mean(axis=1), [0.025, 0.975])
    return f"{v.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


print("\nhalf and half after cost:", ci(a), "| control", ci(b), "| difference", ci(a - b))
low = float(ci(a).split("[")[1].split(",")[0])
print("ORDER:", "EARNS" if low > 0 and all(a.loc[h].mean() > 0 for h in P.HALVES.values()) else "NOT SHOWN TO EARN", "|", "BETTER" if float(ci(a - b).split("[")[1].split(",")[0]) > 0 else "NOT SHOWN BETTER",
      "| worst run TILT within twice half and half:", bool(new.loc["TILT", "worst run"] >= 2 * new.loc["FIXED", "worst run"]))
