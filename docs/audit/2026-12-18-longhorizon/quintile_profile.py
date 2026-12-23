"""LONGHORIZON post-hoc reading (NOT pre-registered; written after the rule was read): why a positive rank IC gives a
negative quintile spread. Usage: python quintile_profile.py ARTIFACT RUN_DIR H OUT_JSON
Per fold (seed mean of mu over the fold's seeds): the mean and median K-bar return of each mu quintile per time, the
median NATR of each quintile, and three books per time (gross bp a K-bar hold): equal-weight top-minus-bottom
quintile, the same weighted 1/NATR, and a rank-weighted book (weights = demeaned rank of mu, gross 1 a side)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.core.schema import LAST_COLUMNS, TS_COL
from nig_timenet_torch.data_io.asset_index import row_coins
from nig_timenet_torch.data_io.loading import LoaderSettings, load_dataset

L = {c: i for i, c in enumerate(LAST_COLUMNS)}


def main() -> None:
    art, run, h, out = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    ds = load_dataset(LoaderSettings(name=art, local_dir="")).dataset
    lc = np.asarray(ds["last_candles"])
    fo = list(ds["feature_order"])
    base = pd.DataFrame({"ret": lc[:, L["future_close"]] / lc[:, L["last_close"]] - 1.0,
                         "natr": np.asarray(ds["X_4h"][:, -1, fo.index("NATR_14")], dtype=np.float64)},
                        index=pd.MultiIndex.from_arrays([lc[:, TS_COL].astype("int64"),
                                                         row_coins(ds, np.arange(len(lc))).astype(str)]))
    res = {}
    for fold in (0, 1, 2):
        parts = [pd.read_parquet(p, columns=["timestamp", "asset", "y_close"])
                 for p in sorted(run.glob(f"fold_{fold:03d}_seed_*/test_table.parquet"))]
        s = pd.concat([pd.DataFrame({"ts": pd.DatetimeIndex(t["timestamp"]).asi8, "coin": t["asset"].astype(str),
                                     "mu": t["y_close"].to_numpy()}) for t in parts]).groupby(["ts", "coin"]).mean()
        d = s.join(base, how="inner").dropna()
        d["q"] = d.groupby(level=0)["mu"].transform(lambda x: np.ceil(x.rank(pct=True) * 5).clip(1, 5))
        prof = d.groupby("q").agg(mean_bp=("ret", lambda x: x.mean() * 1e4),
                                  median_bp=("ret", lambda x: x.median() * 1e4), natr=("natr", "median"))
        books = {"equal": [], "inv_natr": [], "rank": []}
        times = np.sort(d.index.get_level_values(0).unique())
        for t in times[::h]:
            x = d.xs(t, level=0)
            if len(x) < 20:
                continue
            top, bot = x[x.q == 5], x[x.q == 1]
            books["equal"].append(top.ret.mean() - bot.ret.mean())
            wt, wb = 1 / top.natr.clip(lower=1e-9), 1 / bot.natr.clip(lower=1e-9)
            books["inv_natr"].append((wt * top.ret).sum() / wt.sum() - (wb * bot.ret).sum() / wb.sum())
            r = x.mu.rank()
            w = r - r.mean()
            books["rank"].append(float((w * x.ret).sum() / (w.abs().sum() / 2)))
        res[f"fold{fold}"] = {"seeds": len(parts), "profile": prof.round(2).to_dict(),
                              "books_bp": {k: {"mean": float(np.mean(v) * 1e4), "pos": float(np.mean(np.array(v) > 0)),
                                               "n": len(v)} for k, v in books.items()}}
        print(fold, json.dumps(res[f"fold{fold}"]), flush=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
