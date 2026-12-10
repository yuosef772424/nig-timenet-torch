"""Round R2r (PREREGISTERED.md "Round R2r"): E5 with the sign rule dropped. Per timestamp, long the top 2.5 % and short
the bottom 2.5 % of the four-seed margin, whatever its sign ("rank"), against E5's split rule (long only when m > 0,
short only when m < 0). Ens scale (the day sum of the trades), 5-bar hold on the centred move, model sizing.
Usage: e5_rank.py OUT_A OUT_B
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import day_pnl, sides
from c1d_sides import show
from edge import fwd
from forest_merges import TAKER, centred
from read_r5 import load
from runs import runs_and_folds


def rank_sides(m, ts):
    up = pd.Series(m).groupby(ts).rank(pct=True).to_numpy()
    down = pd.Series(-m).groupby(ts).rank(pct=True).to_numpy()
    return np.where(up > 0.975, 1.0, np.where(down > 0.975, -1.0, 0.0))


def main(a, b):
    runs, folds = runs_and_folds(a, b)
    key = ["time", "coin"]
    day, gross = {}, {}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        books = {"split": sides(m, ts, "split"), "rank": rank_sides(m, ts)}
        for bk, sd in books.items():
            for leg, f in (("both", lambda x: x), ("long", lambda x: np.where(x > 0, x, 0.0)),
                           ("short", lambda x: np.where(x < 0, x, 0.0))):
                v = f(sd)
                t = (v != 0) & np.isfinite(rk)
                gross.setdefault((bk, leg), []).append(v[t] * rk[t])
                for cn, cost in (("maker", RT), ("taker", TAKER)):
                    day.setdefault((bk, leg, cn), []).append(day_pnl(j, v, s, rk, cost))
        print(f"== {fold}: rank longs {int((books['rank'] > 0).sum())} shorts {int((books['rank'] < 0).sum())}",
              flush=True)
    for cn in ("maker", "taker"):
        print(f"== {cn} ({RT if cn == 'maker' else TAKER} round trip; ens scale)")
        for bk in ("split", "rank"):
            for leg in ("both", "long", "short"):
                show(f"{bk} {leg}", day[(bk, leg, cn)], np.concatenate(gross[(bk, leg)]))


if __name__ == "__main__":
    main(*sys.argv[1:3])
