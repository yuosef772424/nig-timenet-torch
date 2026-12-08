"""Round 17m (PREREGISTERED.md, "Round 17m"): robustness of DK20 on Y365 (per seed, placebo, band / cap, no5, side).
Usage: dynamic_robust.py A_OUT B_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from account import block_ci, drawdown
from books_r11 import margin
from books_side import sides
from dynamic import mat, simulate
from ens_filters import conviction
from forest_merges import TAKER
from read_r5 import load

DRAWS = 30


def band(m, ts, q):
    pct = pd.Series(m).groupby(ts).rank(pct=True).to_numpy()
    return np.where(pct > 1 - q, 1.0, np.where(pct <= q, -1.0, 0.0))


def summary(name, days, expos):
    ex = float(np.mean(expos))
    series = [d / ex for d in days]
    pooled = pd.concat(series)
    lo, hi = block_ci(series)
    dd = drawdown(pooled.to_numpy())
    folds = sum(s.mean() > 0 for s in series)
    print(f"  {name:20s} day {pooled.mean() * 100:+.3f}% [block90 {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{folds}/{len(series)} | maxDD {dd * 100:.1f}% Calmar {pooled.mean() * 365 / dd:.2f}", flush=True)
    return pooled.mean(), folds


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    out = {}
    rng = np.random.default_rng(0)

    def add(cx, name, ent, keep, cap=30):
        pnl, flow, expo, _, _ = simulate(ent, keep, cx["w"], cx["r"], cx["rbar"], True, cap)
        idx = cx["idx"]
        d = out.setdefault(name, ([], []))
        d[0].append((pd.Series(pnl, idx) - pd.Series(flow, idx) * TAKER / 2).groupby(idx.floor("D")).sum())
        d[1].append(expo.mean())

    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        ix = pd.MultiIndex.from_frame(j[key])
        per = [t[key].assign(m=margin(t)).set_index(key)["m"].reindex(ix).to_numpy() for t in tabs]
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(ix).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        idx = pd.date_range(j["time"].min(), j["time"].max(), freq="4h")
        cols = sorted(j["coin"].unique())
        r = mat(j, j["y_ret"].to_numpy(), idx, cols, np.nan)
        rbar = np.nanmean(r, axis=1)
        cx = {"idx": idx, "w": mat(j, np.clip(s.mean() / s, 0.2, 5.0), idx, cols, 0.0),
              "r": np.where(np.isfinite(r), r, 0.0), "rbar": np.where(np.isfinite(rbar), rbar, 0.0)}

        def g(v, j=j, idx=idx, cols=cols):
            return mat(j, v, idx, cols, 0.0)

        m = np.mean(per, axis=0)
        side = sides(m, ts, "split")
        kside = np.where(conviction(m, side, j["time"]), side, 0.0)
        k20 = g(band(m, ts, 0.20))
        ke = g(kside)
        add(cx, "DK20", ke, k20)
        for q in (0.15, 0.25):
            add(cx, f"band {q:.2f}", ke, g(band(m, ts, q)))
        for cap in (20, 40):
            add(cx, f"cap {cap}", ke, k20, cap)
        add(cx, "long only", g(np.where(kside > 0, kside, 0.0)), k20)
        add(cx, "short only", g(np.where(kside < 0, kside, 0.0)), k20)
        top5 = pd.Series(j["coin"].to_numpy()[kside != 0]).value_counts().index[:5]
        add(cx, "no5", g(np.where(j["coin"].isin(top5).to_numpy(), 0.0, kside)), k20)
        for i, p in enumerate(per):
            si = sides(p, ts, "split")
            add(cx, f"seed {runs[i][1]}", g(np.where(conviction(p, si, j["time"]), si, 0.0)), g(band(p, ts, 0.20)))
        # placebo: E's entries thinned at random to K's count within each timestamp
        n_k = pd.Series(kside != 0).groupby(ts).transform("sum").to_numpy()
        for dr in range(DRAWS):
            u = pd.Series(np.where(side != 0, rng.random(len(j)), np.inf)).groupby(ts).rank(method="first").to_numpy()
            add(cx, f"placebo {dr}", g(np.where((side != 0) & (u <= n_k), side, 0.0)), k20)
        print(f"== {fold}: E {(side != 0).sum()} K {(kside != 0).sum()} top5 {list(top5)}", flush=True)
    print("== pooled, relative book, taker, per capital")
    res = {n: summary(n, *v) for n, v in out.items() if not n.startswith("placebo")}
    pl = np.array([pd.concat([d / np.mean(out[f"placebo {i}"][1]) for d in out[f"placebo {i}"][0]]).mean()
                   for i in range(DRAWS)])
    print(f"  placebo ({DRAWS} draws) day mean {pl.mean() * 100:+.3f}% p95 {np.quantile(pl, 0.95) * 100:+.3f}% max "
          f"{pl.max() * 100:+.3f}% | DK20 {res['DK20'][0] * 100:+.3f}%")
    seeds = [n for n in res if n.startswith("seed")]
    print(f"  rule: per seed {sum(res[n][0] > 0 and res[n][1] >= 5 for n in seeds)}/{len(seeds)} (>= 3) | placebo "
          f"{'above' if res['DK20'][0] > np.quantile(pl, 0.95) else 'NOT above'} p95 | band / cap "
          f"{sum(res[n][0] > 0 and res[n][1] >= 5 for n in ('band 0.15', 'band 0.25', 'cap 20', 'cap 40'))}/4")


if __name__ == "__main__":
    main(*sys.argv[1:3])
