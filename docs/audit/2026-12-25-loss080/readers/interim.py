"""Round LOSS080, part A, an interim look the owner asked for (2026-12-25): MANY's long training at its newest weights on the quarters there are,
against the recorded MANY on the same days. Decides nothing. ``python -W ignore .../interim.py CACHE.pkl RUNS MANY_DIR`` (seed 20)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers", "docs/audit/2026-12-25-loss080/readers"]
import bad_read as Q  # noqa: E402
import tilt_read as T  # noqa: E402
import xs_run as R  # noqa: E402

c, runs = pd.read_pickle(sys.argv[1]), Path(sys.argv[2])
uni, days = c["uni"], c["buy"].index
gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
net5, half = gain["buy"].where(ok), pd.Series(0.5, days)
folds = {str(q): np.flatnonzero(te) for q, _, _, te in R.folds(uni.index)}
have = sorted(p.name for p in runs.iterdir())
old = {s: pd.DataFrame(np.nan, uni.index, uni.columns) for s in (20, 21)}
for q in have:
    for s in old:
        old[s].iloc[folds[q]] = next(np.load(f) for f in Path(sys.argv[3]).rglob(f"many_s{s}/{q}.npy")).astype(np.float64)
sigs = {f"recorded, seed {s}": v for s, v in old.items()}
for e in (25, 50, 100, 200, 300, 400, 500, 0):
    z, n, at = pd.DataFrame(np.nan, uni.index, uni.columns), 0, []
    for q in have:
        log = [json.loads(v) for v in (runs / q / "log.jsonl").read_text().splitlines() if v.endswith("}")]
        k = e or max(int(f.stem[1:]) for f in (runs / q).glob("e*.npz"))
        if (runs / q / f"e{k:03d}.npz").exists():
            z.iloc[folds[q]], n = np.load(runs / q / f"e{k:03d}.npz")["test"].astype(np.float64), n + 1
            at.append(f"{q}: {k} ({log[k - 1]['train']:.3f})")
    if n == len(have):
        sigs[f"epoch {e}" if e else "newest"] = z
    if not e:
        print("newest epoch (training loss):", ", ".join(at))
rows, per = {}, {}
for k, z in sigs.items():
    s = z.where(uni).loc[days].rank(axis=1, pct=True)
    s = s[s.notna().any(axis=1)]
    x = T.book(s.reindex(days), half, gain, ok, risk).dropna()
    b, d = (gain[a].where(p).mean(axis=1).loc[s.index] for a, p in zip(("buy", "sell"), Q.picks(s.reindex(days), ok, risk, 10), strict=True))
    rows[k] = {"days": len(x), "half and half, net": x.mean(), "days lost %": 100 * (x < 0).mean(), "longest": Q.in_runs(x)[1], "worst run": Q.runs(x)["sum"].min(),
               "rank IC": s.corrwith(net5.loc[s.index], axis=1, method="spearman").mean(), "buys 10 %": b.mean(), "buys lost %": 100 * (b < 0).mean(), "sells 10 %": d.mean(), "sells lost %": 100 * (d < 0).mean()}
    per[k] = x.groupby(x.index.to_period("Q")).mean()
print(pd.DataFrame(rows).T.round(3).to_string())
print("\nhalf and half by quarter, % a trade\n" + pd.DataFrame(per).T.round(2).to_string())
