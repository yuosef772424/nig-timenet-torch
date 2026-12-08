"""Is R7's decision book a high-volatility (beta) bet in a bull market? Compare it with long books that pick the same
number of rows by predicted sigma, by realised past volatility proxy (|asym|), and at random (5-bar hold, net)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd

RT = 0.0016
R = "/content/drive/MyDrive/crypto/nig_timenet_runs"
arm, seed = sys.argv[1], int(sys.argv[2])
d = f"{R}/modular-rolling-{arm}-001/{'out_s1' if seed == 1 else 'out'}/fold_000_seed_{seed}"
f = pd.read_parquet(f"{d}/panel_frame_test.parquet").reset_index(drop=True)
t = pd.read_parquet(f"{d}/test_table.parquet").drop(columns="timestamp").rename(
    columns={"prediction_made_at": "time", "asset": "coin"})
t["time"] = pd.to_datetime(t["time"]).dt.tz_localize(None)
f["time"] = pd.to_datetime(f["time"])
cols = [c for c in t.columns if "decision_logits" in c]
j = f.merge(t[["time", "coin", *cols]], on=["time", "coin"], validate="1:1")
r5 = fwd(j, 5)
r5rel = r5 - pd.Series(r5).groupby(j["time"]).transform("mean").to_numpy()
a = j[cols].to_numpy().argmax(1)
sel = a == 0
n = sel.sum()


def show(name, m):
    p = r5[m] - RT
    p = p[np.isfinite(p)]
    q = r5rel[m] - RT
    q = q[np.isfinite(q)]
    print(f"{name:28s} n {len(p):5d} net {p.mean() * 100:+.3f}% hit {np.mean(p > 0):.3f} "
          f"win/loss {p[p > 0].mean() / -p[p <= 0].mean():.2f} | relative net {q.mean() * 100:+.3f}% hit "
          f"{np.mean(q > 0):.3f} w/l {q[q > 0].mean() / -q[q <= 0].mean():.2f} | days "
          f"{j.loc[m, 'time'].dt.floor('D').nunique()}")


show("decision longs", sel)
for name, s in (("top sigma (pred vol)", j["sigma"].to_numpy()), ("top |asym|", np.abs(j["asym"].to_numpy())),
                ("top ret_1d (momentum)", j["ret_1d"].to_numpy()), ("bottom ret_1d (dip)", -j["ret_1d"].to_numpy())):
    th = np.sort(s)[-n]
    show(name, s >= th)
rng = np.random.default_rng(0)
show("random rows", rng.random(len(j)) < n / len(j))
print("decision longs: mean sigma", j.loc[sel, "sigma"].mean(), "vs all", j["sigma"].mean(),
      "| mean ret_1d", j.loc[sel, "ret_1d"].mean(), "vs", j["ret_1d"].mean())
print("coins:", j.loc[sel, "coin"].value_counts().head(8).to_dict())
by_day = pd.Series(np.where(sel, r5 - RT, np.nan)).groupby(j["time"].dt.floor("D")).mean().dropna()
print(f"days with trades {len(by_day)}, winning days {np.mean(by_day > 0):.2f}, best 5 days share of total "
      f"{by_day.nlargest(5).sum() / by_day.sum():.2f}")
