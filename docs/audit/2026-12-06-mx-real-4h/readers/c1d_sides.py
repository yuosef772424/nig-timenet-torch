"""Round C1d (PREREGISTERED.md, "Round C1d", owner 2026-12-08): E5's long leg and short leg, apart.
E5 = round 17d's book (four seeds' margins averaged, split, 5-bar hold, model sizing). Usage:
c1d_sides.py Y365_OUT Y365B_OUT. Information only: no arm is adopted or dropped on it.
1. each leg on the centred move (rel, the judged book) and on the coin's own move (abs, no hedge), maker and taker:
   P&L per day (the day sum of the trades), block CI, folds > 0, Calmar, gross per trade, trades, hit rate;
2. the market's own 5-bar move (the timestamp's mean) on the leg's trades: what the centring added or removed;
3. how much one coin moves the centre: per timestamp, the gap mean - median of the 5-bar moves, the share of
   timestamps where the most extreme coin alone shifts the mean by more than the median absolute move, and E5 graded
   on median-centred and leave-one-out-centred moves (evaluation only: the model is not retrained).
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import TAKER, centred
from read_r5 import load
from runs import runs_and_folds
from x2_overlay import calmar


def show(name, per_fold, gross):
    v = pd.concat(per_fold)
    lo, hi = boot_ci(v.to_numpy())
    c, dd = calmar(per_fold)
    print(f"  {name:22s} {v.mean() * 100:+.3f}%/day [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(f.mean() > 0 for f in per_fold)}/{len(per_fold)} | Calmar {c:.2f} (maxDD {dd * 100:.0f}%) | "
          f"gross/trade {np.mean(gross) * 100:+.3f}% n {len(gross)} hit {np.mean(gross > 0):.2f} | per fold "
          + " ".join(f"{f.mean() * 100:+.2f}" for f in per_fold), flush=True)


def loo(v, ts):
    """Leave-one-out centring: each coin minus the mean of the OTHER coins of its timestamp."""
    g = pd.Series(v).groupby(ts)
    n = g.transform("count").to_numpy()
    return v - (g.transform("sum").to_numpy() - v) / np.maximum(n - 1, 1)


def med(v, ts):
    return v - pd.Series(v).groupby(ts).transform("median").to_numpy()


def main(a, b):
    runs, folds = runs_and_folds(a, b)
    key = ["time", "coin"]
    legs = {"both": lambda x: x, "long": lambda x: np.where(x > 0, x, 0.0), "short": lambda x: np.where(x < 0, x, 0.0)}
    day, gross, mkt = {}, {}, {}
    gap, dom, shares, ics = [], [], [], []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        raw = fwd(j, 5)
        rets = {"rel": centred(raw, ts), "abs": raw, "rel-median": med(raw, ts), "rel-loo": loo(raw, ts)}
        side = sides(m, ts, "split")
        centre = raw - rets["rel"]
        lg = np.mean([t[key].join(t[[c for c in t.columns if "decision_logits" in c]]).set_index(key)
                      .reindex(idx).to_numpy() for t in tabs], axis=0)
        shares.append(np.bincount(np.nanargmax(lg, 1), minlength=3) / len(lg))
        f = pd.DataFrame({"ts": ts, "m": m, "r": rets["rel"]}).dropna()
        rk = f.groupby("ts")[["m", "r"]].rank()
        ics.append(rk["m"].groupby(f["ts"]).corr(rk["r"]).mean())
        for leg, f in legs.items():
            sd = f(side)
            t = (sd != 0) & np.isfinite(raw)
            mkt.setdefault(leg, []).append(np.sign(sd[t]) * centre[t])
            for rn, rk in rets.items():
                for cn, cost in (("maker", RT), ("taker", TAKER)):
                    if cn == "taker" and rn not in ("rel", "abs"):
                        continue
                    day.setdefault((leg, rn, cn), []).append(day_pnl(j, sd, s, rk, cost))
                gross.setdefault((leg, rn), []).append(sd[t] * rk[t])
        p = pd.DataFrame({"ts": ts, "r": raw}).dropna()
        g = p.groupby("ts")["r"]
        mean, median, n = g.transform("mean"), g.transform("median"), g.transform("count")
        mad = (p["r"] - median).abs().groupby(p["ts"]).transform("median")
        shift = ((p["r"] - median).abs() / n)                 # one coin's pull on the mean, against the median
        gap.append((mean - median).groupby(p["ts"]).first().abs().to_numpy())
        dom.append((shift.groupby(p["ts"]).max() > mad.groupby(p["ts"]).first()).to_numpy())
        print(f"== {fold}: E5 trades long {int((side > 0).sum())} short {int((side < 0).sum())}", flush=True)
    for cn in ("maker", "taker"):
        print(f"== 1. legs at {cn} ({RT if cn == 'maker' else TAKER} round trip; ens scale: the day sum of the trades)")
        for rn in ("rel", "abs"):
            for leg in legs:
                show(f"{leg} {rn}", day[(leg, rn, cn)], np.concatenate(gross[(leg, rn)]))
    print("== 2. the market's own 5-bar move on the leg's trades (sign of the trade x the timestamp mean)")
    for leg in legs:
        v = np.concatenate(mkt[leg])
        print(f"  {leg:6s} mean {np.nanmean(v) * 100:+.3f}% per trade (abs = rel + this) n {len(v)}")
    sh = np.mean(shares, axis=0)
    print(f"== the decision head: argmax shares long {sh[0]:.1%} short {sh[1]:.1%} flat {sh[2]:.1%} (four seeds' "
          f"logits averaged) | margin rank IC with the centred 5-bar move per fold "
          + " ".join(f"{x:+.4f}" for x in ics) + f" mean {np.mean(ics):+.4f}")
    print("== 3. how far one coin moves the centre")
    g, d = np.concatenate(gap), np.concatenate(dom)
    print(f"  |mean - median| of the 5-bar moves per timestamp: median {np.median(g) * 100:.3f}% "
          f"p90 {np.quantile(g, 0.9) * 100:.3f}% | timestamps where one coin shifts the mean by more than the median "
          f"absolute move: {np.mean(d):.1%}")
    for rn in ("rel", "rel-median", "rel-loo"):
        show(f"E5 graded {rn}", day[("both", rn, "maker")], np.concatenate(gross[("both", rn)]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
