"""Round LOSS080: a direction arm by quarter, information only. ``python -W ignore .../tilt_quarters.py CACHE.pkl RUNS RECORDED_DIR ARM`` (epoch 24)."""
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers", "docs/audit/2026-12-25-loss080/readers"]
import bad_read as Q  # noqa: E402
import tilt_read as T  # noqa: E402

c, arm = pd.read_pickle(sys.argv[1]), sys.argv[4]
uni, days = c["uni"], c["buy"].index
gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
market, half = gain["buy"].where(ok).mean(axis=1), pd.Series(0.5, days)
z, mid, _ = T.runs_of(Path(sys.argv[2]), arm, 24, uni)
up = sum((v.gt(m, axis=0).where(v.notna())).mean(axis=1) for v, m in zip(z, mid, strict=True)).loc[days] / len(z)
level = sum(v.mean(axis=1) - m for v, m in zip(z, mid, strict=True)).loc[days] / len(z)
sig = sum(v.rank(axis=1, pct=True) for v in z).loc[days] / len(z)
t = pd.DataFrame({"TILT": T.book(sig, up, gain, ok, risk), "FIXED": T.book(sig, half, gain, ok, risk),
                  "recorded": T.book(Q.scores(sys.argv[3], uni)[0].loc[days], half, gain, ok, risk), "all buys": market, "called up %": 100 * up, "level": level}).dropna()
q = t.groupby(t.index.to_period("Q")).agg("mean").drop(columns="level")
q["corr. level, market"] = [g["level"].corr(g["all buys"], method="spearman") for _, g in t.groupby(t.index.to_period("Q"))]
print(arm, "by quarter\n" + q.round(2).to_string())
print("quarters above 0:", (q[["TILT", "FIXED", "recorded"]] > 0).sum().to_dict(), "of", len(q), "| TILT over recorded in", int((q["TILT"] > q["recorded"]).sum()))
d = t["TILT"] - t["FIXED"]
print(f"TILT less FIXED {d.mean():+.2f}; without its best 5 % of days {d[d < d.quantile(.95)].mean():+.2f}; without its worst 5 % too {d[(d < d.quantile(.95)) & (d > d.quantile(.05))].mean():+.2f}")
