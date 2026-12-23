import sys; from pathlib import Path
sys.path.insert(0, "/content/nig_early/lab/xs")
import pandas as pd, xs_book as B, xs_data as X, xs_run as R, xs_read as D
O = Path("/content/drive/MyDrive/crypto/nig_timenet_runs/xs1-001/shuffle"); f = {"float_format": lambda v: f"{v:.3f}"}
m = X.load("/content/xs"); uni = X.universe(m); y = X.label(m, uni); s = D.gpu_arms(O, y.index, y.columns)["MASTER_S0"]
print(pd.DataFrame({"SHUFFLE": B.read(s, m, uni, y, *R.JUDGED)}).T.to_string(**f)); p = B.pnl(B.weights(s, m, uni), m).loc[slice(*R.JUDGED)]
print((p["net"].groupby(p.index.to_period("Q")).sum() * 100).round(2).to_dict()); print("gross CI90", [round(v * 100, 3) for v in B.block_ci(p["gross"].to_numpy())])
real = D.gpu_arms(O.parent / "out", y.index, y.columns); a = s.where(uni).loc[slice(*R.JUDGED)].rank(axis=1)
print("agreement with the real seeds", {k: round(a.corrwith(v.where(uni).loc[slice(*R.JUDGED)].rank(axis=1), axis=1).mean(), 3) for k, v in real.items() if "MASTER" in k})
