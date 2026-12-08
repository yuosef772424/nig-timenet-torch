"""What did M2's decision margin learn? Spearman with known signals, inside the timestamp; coin and hour concentration
of its top 5 % book; the book split by side."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd
from read_r5 import load, side_book

for seed in (0, 1):
    j = load(f"{sys.argv[1]}/fold_000_seed_{seed}")
    ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    days = j["time"].dt.floor("D").to_numpy()
    r5 = fwd(j, 5)
    r1 = j["y_ret"].to_numpy()
    rel5 = r5 - pd.Series(r5).groupby(ts).transform("mean").to_numpy()
    s = np.exp(j["y_close_difficulty"].to_numpy())
    w = np.clip(s.mean() / s, 0.2, 5.0)
    lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    m = p[:, 0] - p[:, 1]
    rk = lambda v: pd.Series(v).groupby(ts).rank(pct=True).to_numpy()   # noqa: E731, B023
    # last-bar return: the previous row's y_ret of the same coin
    prev = j.sort_values("time").groupby("coin")["y_ret"].shift(1).reindex(j.index).to_numpy()
    cand = {"mu": j["mu"], "ret_1d": j["ret_1d"], "last 4h ret": prev, "asym": j["asym"], "sigma": j["sigma"],
            "difficulty s": s, "pred_high": j["pred_high"], "pred_low": j["pred_low"], "ridge": None}
    print(f"== seed {seed}: within-timestamp Spearman of the margin with")
    rm = rk(m)
    for k, v in cand.items():
        if v is None:
            continue
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        print(f"   {k:12s} {np.corrcoef(rm[ok], rk(v)[ok])[0, 1]:+.3f}")
    ok = np.isfinite(rel5)
    print(f"   (realised rel 5-bar: {np.corrcoef(rm[ok], rk(rel5)[ok])[0, 1]:+.3f}, realised next 4h rel: "
          f"{np.corrcoef(rm[np.isfinite(r1)], rk(r1)[np.isfinite(r1)])[0, 1]:+.3f})")
    sel = rk(np.abs(m)) > 0.95
    side = np.where(sel, np.sign(m), 0.0)
    print(f"   long side  {side_book(np.where(side > 0, 1.0, 0.0), rel5, w, days)}")
    print(f"   short side {side_book(np.where(side < 0, -1.0, 0.0), rel5, w, days)}")
    cc = j.loc[sel, "coin"].value_counts(normalize=True)
    print(f"   coins in the book: {sel.sum()} rows, {cc.size} coins, top 5 share {cc.head(5).sum():.2f}: "
          f"{cc.head(5).round(3).to_dict()}")
    hr = j.loc[sel, "time"].dt.hour.value_counts(normalize=True).sort_index().round(2).to_dict()
    print(f"   hours: {hr}")
    # does the edge survive removing the top 5 coins of the book?
    top5 = set(cc.head(5).index)
    side2 = np.where(j["coin"].isin(top5).to_numpy(), 0.0, side)
    print(f"   without its top 5 coins {side_book(side2, rel5, w, days)}")
