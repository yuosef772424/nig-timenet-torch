import sys; from pathlib import Path
sys.path.insert(0, "/content/nig_early/lab/xs")
import pandas as pd, xs_book as B, xs_data as X, xs_run as R, xs_read as D
O = Path("/content/drive/MyDrive/crypto/nig_timenet_runs/xs1-001"); f = {"float_format": lambda v: f"{v:.3f}"}
m = X.load("/content/xs"); uni = X.universe(m); y = X.label(m, uni)
for name, sig, sp in (("EARLY", {**D.gpu_arms(O / "early", y.index, y.columns), **R.rules(m)}, R.EARLY), ("JUDGED", {k: v for k, v in D.gpu_arms(O / "out", y.index, y.columns).items() if k.startswith("KF")}, R.JUDGED)):
    print(name, sp, "\n", pd.DataFrame({k: B.read(s, m, uni, y, *sp) for k, s in sig.items()}).T.to_string(**f))
    q = {}
    for k, s in sig.items():
        p = B.pnl(B.weights(s, m, uni), m).loc[slice(*sp), "net"]; q[k] = p.groupby(p.index.to_period("Q")).sum() * 100
        if k.startswith("MASTER"): print(k, "at 0.15 %:", round(B.pnl(B.weights(s, m, uni), m, .0015).loc[slice(*sp), "net"].mean() * 100, 3))
    print(pd.DataFrame(q).T.to_string(**f), flush=True)
a = D.gpu_arms(O / "early", y.index, y.columns); s = slice(*R.EARLY); ra, rb = (a[k].where(uni).loc[s].rank(axis=1, pct=True) for k in ("MASTER_S0", "MASTER_S1"))
print("seed agreement", round(ra.corrwith(rb, axis=1).mean(), 3)); e = pd.DataFrame(float("nan"), y.index, y.columns); e.loc[s] = ra + rb
print("INFO mean of two seeds", {k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in B.read(e, m, uni, y, *R.EARLY).items()})
