"""Round 17n (PREREGISTERED.md, "Round 17n"): where DK20's profit sits (equal size against the difficulty size, per
coin). Usage: dynamic_coins.py A_OUT B_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import sides
from dynamic import mat, simulate
from dynamic_robust import band, summary
from ens_filters import conviction
from forest_merges import TAKER
from read_r5 import load


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    out, coin_rows = {}, []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        ix = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(ix).to_numpy() for t in tabs], axis=0)
        diff = np.mean([t.set_index(key)["y_close_difficulty"].reindex(ix).to_numpy() for t in tabs], axis=0)
        s = np.exp(diff)
        ts = j["time"].to_numpy()
        idx = pd.date_range(j["time"].min(), j["time"].max(), freq="4h")
        cols = sorted(j["coin"].unique())
        r = mat(j, j["y_ret"].to_numpy(), idx, cols, np.nan)
        rbar = np.nanmean(r, axis=1)
        rbar, r = np.where(np.isfinite(rbar), rbar, 0.0), np.where(np.isfinite(r), r, 0.0)
        side = sides(m, ts, "split")
        kside = np.where(conviction(m, side, j["time"]), side, 0.0)
        keep = mat(j, band(m, ts, 0.20), idx, cols, 0.0)
        top5 = pd.Series(j["coin"].to_numpy()[kside != 0]).value_counts().index[:5]
        rank = pd.Series(diff).groupby(ts).rank().groupby(j["coin"].to_numpy()).mean()
        sizes = {"difficulty": mat(j, np.clip(s.mean() / s, 0.2, 5.0), idx, cols, 0.0),
                 "equal": mat(j, np.ones(len(j)), idx, cols, 0.0)}
        for no5 in (False, True):
            ent = mat(j, np.where(no5 & j["coin"].isin(top5).to_numpy(), 0.0, kside), idx, cols, 0.0)
            for sname, w in sizes.items():
                name = f"{sname}{' no5' if no5 else ''}"
                d = out.setdefault(name, ([], []))
                pnl, flow, expo, _, _ = simulate(ent, keep, w, r, rbar, True)
                d[0].append((pd.Series(pnl, idx) - pd.Series(flow, idx) * TAKER / 2).groupby(idx.floor("D")).sum())
                d[1].append(expo.mean())
                if no5:
                    continue
                for k, c in enumerate(cols):
                    p1, f1, _, _, _ = simulate(ent[:, [k]], keep[:, [k]], w[:, [k]], r[:, [k]], rbar, True)
                    coin_rows.append({"size": sname, "fold": fold, "coin": c, "net": p1.sum() - f1.sum() * TAKER / 2,
                                      "entries": int((kside[j["coin"].to_numpy() == c] != 0).sum()),
                                      "calm_rank": rank.get(c, np.nan)})
        print(f"== {fold}: K {(kside != 0).sum()} top5 {list(top5)}", flush=True)
    print("== pooled, DK20, relative book, taker, per capital")
    for name, v in out.items():
        summary(name, *v)
    cr = pd.DataFrame(coin_rows)
    for sname, g in cr.groupby("size"):
        t = g.groupby("coin").agg(net=("net", "sum"), entries=("entries", "sum"), calm=("calm_rank", "mean"),
                                  folds_pos=("net", lambda x: int((x > 0).sum())))
        t["share"] = t["net"] / t["net"].sum()
        t = t.sort_values("net", ascending=False)
        print(f"== per coin, {sname} size (net = sum over folds of net P&L in units; calm 1 = calmest of 23)")
        print(t.round(3).to_string())
        print(f"  coins with net > 0: {(t['net'] > 0).sum()}/{len(t)} | top-5 share {t['share'].head(5).sum():.2f} | "
              f"corr(net, calm rank) {t['net'].corr(t['calm'], method='spearman'):+.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
