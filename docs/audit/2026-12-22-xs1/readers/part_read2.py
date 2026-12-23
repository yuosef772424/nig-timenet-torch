"""The finished GPU arms, by the registered book (lab/xs), without touching the running jobs."""
import sys
from pathlib import Path
sys.path.insert(0, "/content/nig-timenet-torch/lab/xs")
import pandas as pd
import xs_book as B, xs_data as X, xs_run as R, xs_read as D
O = Path("/content/drive/MyDrive/crypto/nig_timenet_runs/xs1-001/out")
m = X.load("/content/xs"); uni = X.universe(m); y = X.label(m, uni)
span = slice(*R.JUDGED); ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
qv = m["qv"].rolling(30, min_periods=25).median().where(uni); liquid = uni & qv.ge(qv.median(axis=1), axis=0)
sig = {k: v for k, v in D.gpu_arms(O, y.index, y.columns).items()}
sig["MOM30_check"] = R.rules(m)["MOM30"]
f = {"float_format": lambda v: f"{v:.3f}"}
print(pd.DataFrame({k: B.read(s, m, uni, y, *R.JUDGED) for k, s in sig.items()}).T.to_string(**f), flush=True)
a, q = {}, {}
for k, s in sig.items():
    w = B.weights(s, m, uni); p = B.pnl(w, m).loc[span]; x = p["net"].sort_values(); c = int(len(x) * .05)
    coin = (w * ret - w * m["fund"]).loc[span].sum()
    a[k] = {"net": x.mean() * 100, "cost .15": B.pnl(w, m, .0015).loc[span, "net"].mean() * 100, "tail cut": x.iloc[c:-c].mean() * 100,
            "liquid": B.pnl(B.weights(s, m, liquid), m).loc[span, "net"].mean() * 100, "top coin/sum": coin.abs().max() / abs(coin.sum()),
            "long": (w.clip(lower=0) * ret).loc[span].sum(axis=1).mean() * 100, "short": (w.clip(upper=0) * ret).loc[span].sum(axis=1).mean() * 100}
    q[k] = p["net"].groupby(p.index.to_period("Q")).sum() * 100
print(pd.DataFrame(a).T.to_string(**f)); print(pd.DataFrame(q).T.to_string(**f))

ms = {}
for lag in (4, 8, 16, 28):
    X.LAG = pd.Timedelta(hours=lag); ms[lag] = X.load("/content/xs")
A = [sig[k] for k in ("MASTER_S0", "MASTER_S1")]; ra, rb = (z.where(uni).loc[span].rank(axis=1, pct=True) for z in A)
print("seed agreement, daily rank corr", round(ra.corrwith(rb, axis=1).mean(), 3))
P = {k: B.pnl(B.weights(sig[k], m, uni), m).loc[span, "net"] for k in ("MASTER_S0", "MASTER_S1")}; print("corr of daily net", round(P["MASTER_S0"].corr(P["MASTER_S1"]), 2))
for k in ("MASTER_S0", "MASTER_S1"): print(k, "gross by delay", [round(B.pnl(B.weights(sig[k], m, uni), ms[g]).loc[span, "gross"].mean() * 100, 3) for g in ms])
e = pd.DataFrame(float("nan"), y.index, y.columns); e.loc[span] = ra + rb
print("INFO mean of the two seeds:", {a: (round(b, 3) if not isinstance(b, str) else b) for a, b in B.read(e, m, uni, y, *R.JUDGED).items()})
