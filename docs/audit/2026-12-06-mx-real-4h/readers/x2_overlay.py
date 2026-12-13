"""Round X2 (PREREGISTERED.md, "Round X2"): a TOP_LS overlay on E5, no training. E5 = the four seeds' margins averaged,
split, 5-bar hold on the centred move, model sizing, maker 0.0004 (round 17d). The overlay keeps a long only when
the coin's TOP_LS (log top-trader position long / short, screen_x1.py's panel, known at the row's time) ranks in the
lower half of its timestamp, a short only in the upper half; a row without TOP_LS keeps its trade. The placebo drops
as many of E5's trades at random (same long / short split), 200 draws.
Usage: x2_overlay.py PANEL_PARQUET OUT [OUT ...]"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import TAKER, centred
from read_r5 import load
from runs import runs_and_folds

N_PLACEBO = 200


def calmar(per_fold):
    v = pd.concat(per_fold)
    eq = v.cumsum().to_numpy()
    dd = np.max(np.maximum.accumulate(eq) - eq)
    return v.mean() * 365 / dd if dd > 0 else np.inf, dd


def show(name, per_fold, gross):
    v = pd.concat(per_fold)
    lo, hi = boot_ci(v.to_numpy())
    c, dd = calmar(per_fold)
    print(f"  {name:14s} {v.mean() * 100:+.3f}%/day [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(f.mean() > 0 for f in per_fold)}/{len(per_fold)} | Calmar {c:.2f} (maxDD {dd * 100:.0f}%) | "
          f"gross/trade {np.mean(gross) * 100:+.3f}% n {len(gross)} | per fold "
          + " ".join(f"{f.mean() * 100:+.2f}" for f in per_fold), flush=True)
    return c


def main(panel_path, *outs):
    panel = pd.read_parquet(panel_path, columns=["TOP_LS"]).reset_index().rename(columns={"t": "time"})
    panel["time"] = pd.to_datetime(panel["time"])
    runs, folds = runs_and_folds(*outs)
    key = ["time", "coin"]
    rng = np.random.default_rng(0)
    day = {"E5": [], "X2": [], "E5_taker": [], "X2_taker": []}
    gross = {"E5": [], "X2": []}
    plac = [[] for _ in range(N_PLACEBO)]
    kept_share = []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        side = sides(m, ts, "split")
        top = j[key].merge(panel, on=key, how="left")["TOP_LS"].to_numpy()
        pct = pd.Series(top).groupby(ts).rank(pct=True).to_numpy()
        ok = ~np.isfinite(pct) | ((side > 0) & (pct <= 0.5)) | ((side < 0) & (pct > 0.5))
        x2 = np.where(ok, side, 0.0)
        for name, sd in (("E5", side), ("X2", x2)):
            day[name].append(day_pnl(j, sd, s, rk, RT))
            day[f"{name}_taker"].append(day_pnl(j, sd, s, rk, TAKER))
            t = (sd != 0) & np.isfinite(rk)
            gross[name].append(sd[t] * rk[t])
        n_keep = int((x2 != 0).sum())
        kept_share.append(n_keep / max(1, int((side != 0).sum())))
        taken = np.flatnonzero(side != 0)
        for i in range(N_PLACEBO):
            pick = rng.choice(taken, n_keep, replace=False)
            ps = np.zeros_like(side)
            ps[pick] = side[pick]
            plac[i].append(day_pnl(j, ps, s, rk, RT))
        print(f"== {fold}: E5 trades {len(taken)} kept {n_keep} ({kept_share[-1]:.0%}); TOP_LS known on "
              f"{np.mean(np.isfinite(top[side != 0])):.0%} of E5's trades", flush=True)
    print("== maker 0.0004 (ens scale: the day sum of the trades)")
    g = {k: np.concatenate(v) for k, v in gross.items()}
    c_e5 = show("E5", day["E5"], g["E5"])
    c_x2 = show("X2 overlay", day["X2"], g["X2"])
    pc = np.array([calmar(p)[0] for p in plac])
    pm = np.array([pd.concat(p).mean() for p in plac])
    x2m = pd.concat(day["X2"]).mean()
    print(f"  placebo (random drop to the same count, {N_PLACEBO} draws): mean day median {np.median(pm) * 100:+.3f}% "
          f"95% {np.quantile(pm, 0.95) * 100:+.3f}% | Calmar median {np.median(pc):.2f} "
          f"90% {np.quantile(pc, 0.9):.2f} | "
          f"X2 above {np.mean(pc < c_x2):.0%} of the placebo Calmars, {np.mean(pm < x2m):.0%} of the means")
    gain = (g["X2"].mean() - g["E5"].mean()) * 100
    print(f"  X2 Calmar / E5 Calmar {c_x2 / c_e5:.2f}; gross/trade gain {gain:+.3f}%")
    print("== taker 0.0016 (counted for nothing)")
    show("E5 taker", day["E5_taker"], g["E5"])
    show("X2 taker", day["X2_taker"], g["X2"])


if __name__ == "__main__":
    main(sys.argv[1], *sys.argv[2:])
