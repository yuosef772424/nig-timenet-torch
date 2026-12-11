"""Round E5L (PREREGISTERED.md "Round E5L"): E5's long leg alone, basket-hedged (the centred 5-bar move IS the coin long
and the equal-weight basket short), against the full E5 split book. No training. One arm = the seeds of the given out
folders; the margin is the seed-ensemble mean, sizing is the model's (w = clip(mean s / s, 0.2, 5) with
s = exp(mean y_close_difficulty)), hold 5 bars.
- E5:  every split trade, cost 0.0004 a trade.
- E5L: the split trades with side > 0, cost 2 x 0.0004 a trade (the coin's maker round trip plus the basket's).
Both per capital: the day P&L divided by the day's gross sized exposure: sum of w for E5 (one leg a trade), 2 x sum
of w for E5L (two legs a trade: the coin long and the basket short; lead fix 2026-12-11, before any real read).
Printed per book: pooled day mean, SR / day, block CI90 of the day mean, Calmar (mean x 365 / max drawdown of the
pooled cumulative series, as combo.py), folds > 0.
Rule: E5L wins if Calmar_E5L >= Calmar_E5 AND SR_E5L >= SR_E5 - 0.005 AND CI90 low > 0.
Printed, counted for nothing: the long share of the loss on E5's 5 % worst days.
Usage: e5_long.py OUT [OUT ...]   (the out folders together hold one arm's seeds)"""
import sys

import numpy as np
import pandas as pd
from account import block_ci, drawdown
from books_r11 import RT, margin
from books_side import sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

KEY = ["time", "coin"]


def day_capital(j, side, s, ret, cost, legs=1):
    """Per-capital day P&L of one book (``legs`` legs a trade count in the capital) and the per-day P&L sum."""
    w = np.clip(s.mean() / s, 0.2, 5.0)
    sel = (side != 0) & np.isfinite(ret)
    days = j["time"].dt.floor("D").to_numpy()[sel]
    pnl = pd.Series(w[sel] * (side[sel] * ret[sel] - cost)).groupby(days).sum()
    expo = legs * pd.Series(w[sel]).groupby(days).sum()
    return pnl / expo, pnl, expo


def stats(per_fold):
    pooled = pd.concat(per_fold)
    lo, hi = block_ci(per_fold)
    dd = drawdown(pooled.to_numpy())
    sr = float(pooled.mean() / pooled.std())
    return {"mean": float(pooled.mean()), "sr": sr, "lo": float(lo), "hi": float(hi),
            "calmar": float(pooled.mean() * 365 / dd) if dd > 0 else float("inf"), "dd": dd,
            "folds_pos": sum(f.mean() > 0 for f in per_fold), "n_folds": len(per_fold)}


def show(name, r):
    print(f"  {name:5s} day {r['mean'] * 100:+.3f}% [block90 {r['lo'] * 100:+.3f}, {r['hi'] * 100:+.3f}] "
          f"SR/day {r['sr']:.4f} Calmar {r['calmar']:.2f} (maxDD {r['dd'] * 100:.1f}%) "
          f"folds>0 {r['folds_pos']}/{r['n_folds']}", flush=True)


def main(*outs):
    runs, folds = runs_and_folds(*outs)
    print(f"== runs {len(runs)} folds {len(folds)}", flush=True)
    cap = {"E5": [], "E5L": []}
    parts = []     # per fold: E5 day pnl and expo, and the long leg's pnl under E5's own sizing
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(KEY)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        sd = sides(m, ts, "split")
        e5, e5_pnl, e5_expo = day_capital(j, sd, s, rk, RT)
        e5l, _, _ = day_capital(j, np.where(sd > 0, sd, 0.0), s, rk, 2 * RT, legs=2)
        _, long_sum, _ = day_capital(j, np.where(sd > 0, sd, 0.0), s, rk, RT)    # long leg under E5's cost
        cap["E5"].append(e5.sort_index())
        cap["E5L"].append(e5l.sort_index())
        parts.append(pd.DataFrame({"e5": e5_pnl, "long": long_sum}).fillna(0.0))
        print(f"== {fold}: E5 trades {int((sd != 0).sum())} long {int((sd > 0).sum())}", flush=True)
    res = {k: stats(v) for k, v in cap.items()}
    print("== per capital (E5 cost 0.0004 a trade; E5L cost 0.0008 a trade)")
    for k in ("E5", "E5L"):
        show(k, res[k])
    wins = (res["E5L"]["calmar"] >= res["E5"]["calmar"] and res["E5L"]["sr"] >= res["E5"]["sr"] - 0.005
            and res["E5L"]["lo"] > 0)
    print(f"E5L wins: {bool(wins)}")
    allp = pd.concat(parts)
    worst = allp.sort_values("e5").head(max(1, int(round(0.05 * len(allp)))))
    loss = worst["e5"].sum()
    share = worst["long"].sum() / loss if loss != 0 else float("nan")
    print(f"== long share of E5's loss on its 5 % worst days ({len(worst)} days, E5 pnl sum {loss:+.3f}): {share:.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
