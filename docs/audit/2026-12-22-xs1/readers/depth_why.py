"""Why IC 0.034 does not pay: the chosen depth's score against volatility, and the legs."""
import json, sys; sys.path.insert(0, "/content/nig_early/lab/direct")
from pathlib import Path
import numpy as np, pandas as pd
from ridge_gate import trailing_vol
from nig_timenet_torch.core.config import from_dict
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.jobs import rolling as job
from nig_timenet_torch.workflow import run_common
R = Path("/content/drive/MyDrive/crypto/nig_timenet_runs/direct-001")
c = json.load(open("/content/y365.json")); c = {**c.get("config", c), "artifact": "/content/art_y365", "device": "cpu", "run_dir": "none"}
ds = run_common.load_data(job.run_settings(from_dict(job.RollingConfig, c), "0" * 40)).dataset; lc = ds["last_candles"]
T = pd.DataFrame({"t": lc[:, 3].astype("int64"), "coin": row_coins(ds, np.arange(len(lc))).astype(str), "r": ds["path_close"][:, 4], "vol": trailing_vol(ds)}).set_index(["t", "coin"])
def ic(j, a, b): k = j.groupby("t")[[a, b]].rank(); return k.groupby(j["t"]).apply(lambda g: g[a].corr(g[b])).mean()
P = []
for s in (0, 1, 2):
    j = pd.concat([pd.read_parquet(R / f"d2_s{s}/fold_{f:03d}_seed_{s}/test_table.parquet", columns=["timestamp", "asset", "y_close"]).assign(f=f) for f in range(7)])
    j["t"] = pd.to_datetime(j["timestamp"]).astype("int64"); j["coin"] = j["asset"].astype(str); j = j.join(T, on=["t", "coin"]).dropna(subset=["vol"]).reset_index(drop=True); P.append(j["y_close"].to_numpy())
j["p"] = j["y_close"]; j["y"] = j["r"] / j["vol"]; j["lowvol"] = -j["vol"]; j["ens"] = sum(pd.Series(p).groupby(j["t"]).rank() for p in P)
print("seed agreement (rank corr):", [round(float(pd.Series(P[a]).groupby(j["t"]).rank().corr(pd.Series(P[b]).groupby(j["t"]).rank())), 2) for a, b in ((0, 1), (0, 2), (1, 2))])
print("score vs low vol", round(ic(j, "ens", "lowvol"), 3), "| IC score->move/vol", round(ic(j, "ens", "y"), 4), "score->raw move", round(ic(j, "ens", "r"), 4), "| low vol alone", round(ic(j, "lowvol", "y"), 4), round(ic(j, "lowvol", "r"), 4))
g = j.groupby("t"); j["q"] = np.ceil(g["ens"].rank(pct=True) * 5); j["ex"] = j["r"] - g["r"].transform("mean")
z = j.groupby("q"); print(pd.DataFrame({"mean bp": z["ex"].mean() * 1e4, "median bp": z["ex"].median() * 1e4, "mean vol %": z["vol"].mean() * 100}).round(2).to_string())
v = g["vol"].rank(pct=True); s = g["ens"].rank(pct=True); b = (s * v).groupby(j["t"]).mean()
res = s - (s.corr(v)) * v; j["res"] = res; print("IC of the score with volatility taken out:", round(ic(j, "res", "y"), 4))
