"""Round 6 reading (PREREGISTERED.md round 6): the fixed book (top 5 % per timestamp by |p_long - p_short|, risk-sized,
5-bar hold, maker round trip 0.0004 x w) per fold and pooled, relative and absolute, against placebos.
Extra (not pre-registered, a description): "sur" = the same book from a linear surrogate of the margin, fitted on the
fold's own rows from inputs known at t (within-timestamp ranks of ret_1d, the last 4 h return, sigma, s and
ret_1d x sigma); if it makes what the model's book makes, the model's edge is that simple rule. "no5" = the book
without its fold's 5 most traded coins. "randA" = the random book of the same size and long share on the absolute
move: the market beta that the absolute book ("abs") must beat. "long" / "short" = the relative book split by side
(owner 2026-12-07: does the edge live on one side?). From the owner's 1 h model report (2026-12-07): "fill" = the
book with a maker limit at the entry that fills only if the next bar trades 5 bp through it (the trades that run away
unfilled are "miss": adverse selection); "unit" = every position size 1 (that report: the edge sat in the volatile rows
and 1 / sigma sizing did not help). "tp05" / "tp10" = the absolute book with a take-profit at 0.5 / 1 x the
predicted sigma on the bar closes 1..5 (report 2: a TP at 1 ATR); compare with "abs".
Usage: read_r6.py OUT_DIR [OUT_DIR ...]"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd  # noqa: E402
from read_r5 import load  # noqa: E402

RT, Q, FILL = 0.0004, 0.05, 0.0005


def seeds_of(out):
    """The seeds that have fold folders under OUT_DIR (0 / 1 for most arms, 2 / 3 for W2b)."""
    return sorted({int(d.rsplit("_seed_", 1)[1]) for d in glob.glob(f"{out}/fold_*_seed_*")})



def boot_ci(day_vals, n=2000, seed=0):
    r = np.random.default_rng(seed)
    v = np.asarray(day_vals)
    means = v[r.integers(0, len(v), (n, len(v)))].mean(1)
    return np.quantile(means, [0.05, 0.95])


for out in sys.argv[1:]:
    for seed in seeds_of(out):
        rows, pooled = [], {k: [] for k in ("rel", "long", "short", "abs", "risk", "rand", "randA", "no5",
                                                         "sur", "fill", "miss", "unit", "tp05",
                                                         "tp10")}
        for d in sorted(glob.glob(f"{out}/fold_*_seed_{seed}")):
            if not glob.glob(f"{d}/panel_frame_test.parquet"):      # a fold still training
                continue
            j = load(d)
            ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
            days = j["time"].dt.floor("D")
            r5 = fwd(j, 5)
            mkt = pd.Series(r5).groupby(ts).transform("mean").to_numpy()
            rel5 = r5 - mkt
            s = np.exp(j["y_close_difficulty"].to_numpy())
            w = np.clip(s.mean() / s, 0.2, 5.0)
            lg = j[[c for c in j.columns if "decision_logits" in c]].to_numpy()
            p = np.exp(lg - lg.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            m = p[:, 0] - p[:, 1]
            rk = pd.Series(np.abs(m)).groupby(ts).rank(pct=True).to_numpy()
            side = np.where(rk > 1 - Q, np.sign(m), 0.0)
            srk = pd.Series(s).groupby(ts).rank(pct=True).to_numpy()
            risk = np.where(srk > 1 - Q, 1.0, 0.0)
            rng = np.random.default_rng(int(d[-1]) + 10 * len(rows))
            u = pd.Series(rng.random(len(j))).groupby(ts).rank(pct=True).to_numpy()
            rand = np.where(u > 1 - Q, np.where(rng.random(len(j)) < np.mean(side[side != 0] > 0), 1.0, -1.0), 0.0)
            res = {}
            one = np.ones(len(j))
            top5 = set(j.loc[side != 0, "coin"].value_counts().head(5).index)
            no5 = np.where(j["coin"].isin(top5).to_numpy(), 0.0, side)
            crk = lambda v: pd.Series(v).groupby(ts).rank(pct=True).to_numpy() - 0.5   # noqa: E731, B023
            prev = j.sort_values("time").groupby("coin")["y_ret"].shift(1).reindex(j.index).to_numpy()
            r1d, sg = crk(j["ret_1d"].to_numpy()), crk(j["sigma"].to_numpy())
            okr = np.isfinite(r1d)
            rho1d = np.corrcoef(crk(m)[okr], r1d[okr])[0, 1]           # H25 evidence: the margin on the 1-day return
            feats = np.column_stack([r1d, crk(prev), sg, crk(s), r1d * sg, np.ones(len(j))])
            fok = np.isfinite(feats).all(1)
            coef = np.linalg.lstsq(feats[fok], m[fok], rcond=None)[0]            # the raw margin: its sign is the side
            sm = np.where(fok, np.nan_to_num(feats) @ coef, 0.0)
            r2 = 1 - np.var(m[fok] - sm[fok]) / np.var(m[fok])
            srk2 = pd.Series(np.abs(sm)).groupby(ts).rank(pct=True).to_numpy()
            sur = np.where(fok & (srk2 > 1 - Q), np.sign(sm), 0.0)
            overlap = np.mean(sur[side != 0] == side[side != 0])
            # maker fill: a limit at the entry fills only if the next bar trades FILL through it (fut_low / fut_high
            # are the next 4 h bar's low / high against the entry); the trades that run away unfilled are "miss"
            filled = np.where(side > 0, j["fut_low"].to_numpy() <= -FILL, j["fut_high"].to_numpy() >= FILL)
            fill = np.where(filled, side, 0.0)
            miss = np.where(filled, 0.0, side)
            for name, sd, ret, wt in (("fill", fill, rel5, w), ("miss", miss, rel5, w), ("unit", side, rel5, one)):
                sel = (sd != 0) & np.isfinite(ret)
                pnl = wt[sel] * (sd[sel] * ret[sel] - RT)
                by_day = pd.Series(pnl).groupby(days[sel].to_numpy()).sum()
                pooled[name].append(by_day)
                res[name] = (pnl.mean(), np.mean(pnl > 0), len(pnl), (by_day > 0).mean())
            fill_rate = np.mean(filled[side != 0])
            # take-profit (owner's 1 h report 2: a TP at 1 ATR doubled its long trade): exit at the first bar close
            # 1..5 whose move on the trade's side reaches x * sigma (the predicted 4 h std), else at bar 5; absolute
            # moves, so it is read against "abs"; on bar closes (no intrabar high / low), so it is conservative
            path = np.column_stack([fwd(j, k) for k in range(1, 6)])
            sig = j["sigma"].to_numpy()
            for x, name in ((0.5, "tp05"), (1.0, "tp10")):
                hit = side[:, None] * path >= x * sig[:, None]
                first = np.where(hit.any(1), hit.argmax(1), 4)
                ret = path[np.arange(len(j)), first]
                sel = (side != 0) & np.isfinite(ret)
                pnl = w[sel] * (side[sel] * ret[sel] - RT)
                by_day = pd.Series(pnl).groupby(days[sel].to_numpy()).sum()
                pooled[name].append(by_day)
                res[name] = (pnl.mean(), np.mean(pnl > 0), len(pnl), (by_day > 0).mean())
            for name, sd, ret in (("rel", side, rel5), ("long", np.where(side > 0, 1.0, 0.0), rel5),
                                  ("short", np.where(side < 0, -1.0, 0.0), rel5), ("abs", side, r5),
                                  ("risk", risk, rel5), ("rand", rand, rel5),
                                  ("randA", rand, r5), ("no5", no5, rel5), ("sur", sur, rel5)):
                sel = (sd != 0) & np.isfinite(ret)
                pnl = w[sel] * (sd[sel] * ret[sel] - RT)
                by_day = pd.Series(pnl).groupby(days[sel].to_numpy()).sum()
                pooled[name].append(by_day)
                res[name] = (pnl.mean(), np.mean(pnl > 0), len(pnl), (by_day > 0).mean())
            test_start = j["time"].min().date()
            rows.append((d.split("/")[-1], test_start, np.nanmean(mkt) * 100, res,
                         np.mean(side[side != 0] > 0), r2, overlap, rho1d, fill_rate))
        print(f"== {out.split('/')[-2]} seed {seed}: {len(rows)} folds")
        for name, start, mk, res, ls, r2, ov, rho, fr in rows:
            print(f"  {name} from {start} market 5-bar {mk:+.3f}% long share {ls:.2f} surrogate R2 {r2:.2f} "
                  f"same trade {ov:.2f} margin~ret_1d {rho:+.2f} maker fill {fr:.2f} | "
                  + " | ".join(f"{k} {v[0] * 100:+.3f}% hit {v[1]:.2f} days+ {v[3]:.2f}" for k, v in res.items()))
        for k, parts in pooled.items():
            if not parts:
                continue
            day = pd.concat(parts)
            lo, hi = boot_ci(day.to_numpy())
            pos = sum(1 for r in rows if r[3][k][0] > 0)
            print(f"  pooled {k:4s}: day P&L (sum of positions) mean {day.mean() * 100:+.3f}% "
                  f"[90% {lo * 100:+.3f}, {hi * 100:+.3f}] "
                  f"days {len(day)} winning days {(day > 0).mean():.2f} | folds above 0: {pos}/{len(rows)}")
