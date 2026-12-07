"""Round 15 (PREREGISTERED.md, "Round 15"): does each side of W2's decision margin earn on its own? No training.
- base:   top 5 % per timestamp by |margin|, side = its sign (round 6);
- long5:  top 5 % by margin, long only (margin > 0);
- short5: bottom 5 % by margin, short only (margin < 0);
- split:  top 2.5 % long + bottom 2.5 % short, each side with its own cut.
Sizing, hold, cost and the placebos as `books_r11.py` (the same capital as the 5 % book). Judged on avg4
(avg2 for a 2-seed study); no5 = the book without its fold's 5 most traded coins.
Usage: books_side.py OUT_A OUT_B   (seeds 0 / 1 from OUT_A, 2 / 3 from OUT_B; a round 13 group passes its folder
twice)
  books_side.py OUT_A OUT_B abs 0.0016   (the stress reading: no market hedge, the battery's taker cost)
  books_side.py OUT_A OUT_B rel 0.0016 20   (round 18: a HOLD of 20 bars, each trade sized x 5 / HOLD: the same
  capital as the 5-bar book)"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin
from edge import fwd
from read_r5 import load

BOOKS = ("base", "long5", "short5", "split")
KINDS = ("book", "rand", "no5")    # no5: the book without its fold's 5 most traded coins (round 10's test)


def sides(m, ts, book):
    """+1 / -1 / 0 per row for one book; the cuts are taken within each timestamp."""
    def pct(v):
        return pd.Series(v).groupby(ts).rank(pct=True).to_numpy()
    if book == "base":
        return np.where(pct(np.abs(m)) > 0.95, np.sign(m), 0.0)
    up, down = pct(m), pct(-m)
    if book == "long5":
        return np.where((up > 0.95) & (m > 0), 1.0, 0.0)
    if book == "short5":
        return np.where((down > 0.95) & (m < 0), -1.0, 0.0)
    return np.where((up > 0.975) & (m > 0), 1.0, np.where((down > 0.975) & (m < 0), -1.0, 0.0))


def day_pnl(j, side, s, ret, cost=RT):
    w = np.clip(s.mean() / s, 0.2, 5.0)
    sel = (side != 0) & np.isfinite(ret)
    pnl = w[sel] * (side[sel] * ret[sel] - cost)
    return pd.Series(pnl).groupby(j["time"].dt.floor("D").to_numpy()[sel]).sum()


def placebo(j, side, rng):
    """Random positions, as many per timestamp as the book holds, with the book's long share."""
    ts = j["time"].to_numpy()
    n_per_ts = pd.Series(side != 0).groupby(ts).transform("sum").to_numpy()
    u = pd.Series(rng.random(len(j))).groupby(ts).rank(method="first").to_numpy()
    taken = side != 0
    ls = float(np.mean(side[taken] > 0)) if taken.any() else 0.5
    return np.where(u <= n_per_ts, np.where(rng.random(len(j)) < ls, 1.0, -1.0), 0.0)


def main(a, b, kind="rel", cost=RT, hold=5):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    n = len(runs)       # a 2-seed study (Y365, W2w) is read as avg2: pass its out folder twice
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    day = {(bk, k, i): [] for bk in BOOKS for k in KINDS for i in range(n)}
    rng = np.random.default_rng(0)
    for fold in folds:
        print(f"== {fold}")
        for i, (o, seed) in enumerate(runs):
            j = load(f"{o}/{fold}_seed_{seed}")
            s = np.exp(j["y_close_difficulty"].to_numpy())
            ret = fwd(j, hold)                                    # abs: no market hedge assumed
            if kind == "rel":
                ret = ret - pd.Series(ret).groupby(j["time"].to_numpy()).transform("mean").to_numpy()
            m, ts = margin(j), j["time"].to_numpy()
            line = []
            for bk in BOOKS:
                side = sides(m, ts, bk)
                scale = 5 / hold
                d = day_pnl(j, side, s, ret, cost) * scale
                day[(bk, "book", i)].append(d)
                day[(bk, "rand", i)].append(day_pnl(j, placebo(j, side, rng), s, ret, cost) * scale)
                taken = side != 0
                top5 = j.loc[taken, "coin"].value_counts().head(5).index
                no5 = np.where(j["coin"].isin(top5).to_numpy(), 0.0, side)
                day[(bk, "no5", i)].append(day_pnl(j, no5, s, ret, cost) * scale)
                hit = float(np.mean(side[taken & np.isfinite(ret)] * ret[taken & np.isfinite(ret)] > cost))
                line.append(f"{bk} {d.mean() * 100:+.3f}% n/ts {taken.sum() / len(np.unique(ts)):.2f} hit {hit:.2f}")
            print(f"  seed {seed}: " + " | ".join(line))
    print(f"== pooled avg{n} (rule: >= 5/7 folds > 0, CI > 0, above rand; long5 / split also >= base)")
    for bk in BOOKS:
        for k in KINDS:
            per_fold = [pd.concat([day[(bk, k, i)][f] for i in range(n)], axis=1).fillna(0.0).mean(1)
                        for f in range(len(folds))]
            v = pd.concat(per_fold)
            lo, hi = boot_ci(v.to_numpy())
            seeds = [pd.concat(day[(bk, k, i)]).mean() * 100 for i in range(n)]
            print(f"  {bk:6s} {k:4s} avg{n} {v.mean() * 100:+.3f}% [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
                  f"{sum(f.mean() > 0 for f in per_fold)}/{len(folds)} | per fold "
                  + " ".join(f"{f.mean() * 100:+.2f}" for f in per_fold)
                  + " | seeds " + " ".join(f"{x:+.3f}" for x in seeds) + f" sd {np.std(seeds, ddof=1):.3f}")


if __name__ == "__main__":
    # optional: RET (rel = relative to the timestamp's mean, the judged book; abs = the coin's own move, no hedge)
    # and COST per round trip x size (0.0004 maker, the judged book; 0.0016 = the battery's taker cost)
    main(sys.argv[1], sys.argv[2], *(sys.argv[3:4] or ["rel"]), *(float(c) for c in sys.argv[4:5] or [RT]),
         *(int(h) for h in sys.argv[5:6]))
