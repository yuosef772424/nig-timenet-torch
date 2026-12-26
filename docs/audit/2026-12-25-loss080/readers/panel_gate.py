"""Round LOSS080, part G, the gate on fold 0: ``python -W ignore .../panel_gate.py PLAIN.parquet OWN.parquet RANKOWN.parquet`` (tables of ``lab/xs/panel_long_table.py``)."""
import sys

import pandas as pd

sys.path.insert(0, "docs/audit/2026-12-25-loss080/readers")
import panel_tilt as P  # noqa: E402  (its book, cost and runs)

out = {}
for name, path in zip(("plain", "OWN", "RANKOWN"), sys.argv[1:]):
    f = pd.read_parquet(path)
    f = f[f["fold"] == 0].astype({"coin": str})
    y = 100 * f[f["seed"] == 0].pivot(index="time", columns="coin", values="y_ret").astype("float64")
    m = {s: g.pivot(index="time", columns="coin", values="mu").astype("float64") for s, g in f.groupby("seed")}
    mid = f.groupby("seed")["centre"].first()
    market = y.mean(axis=1)
    sig = sum(v.rank(axis=1, pct=True) for v in m.values()) / len(m)
    up = sum(v.gt(mid[s]).where(v.notna()).mean(axis=1) for s, v in m.items()) / len(m)
    level = sum(v.mean(axis=1) - mid[s] for s, v in m.items()) / len(m)
    r = {f"view s{s}": v.mean(axis=1).corr(market, method="spearman") for s, v in m.items()}
    r |= {"view": level.corr(market, method="spearman"), "rank IC": sig.corrwith(y, axis=1, method="spearman").mean(), "up %": 100 * up.mean()}
    for k, b in {"TILT": P.book(sig, up, y), "FIXED": P.book(sig, pd.Series(0.5, y.index), y)}.items():
        r |= {k: b.mean(), k + " worst run": P.line(b)["worst run"]}
    out[name] = r | {"all buys": market.mean() - P.COST, "moments": len(y)}
t = pd.DataFrame(out).T
print(t.round(3).to_string())
for a in ("OWN", "RANKOWN"):
    r = t.loc[a]
    ok = [min(r["view s0"], r["view s1"]) > 0, r["view"] > t.loc["plain", "view"], r["TILT"] > max(0, r["FIXED"], t.loc["plain", "FIXED"])]
    print(a, "GO ON" if all(ok) else "STOP", dict(zip(("both seeds above 0", "above part F", "TILT pays most"), map(bool, ok))))
