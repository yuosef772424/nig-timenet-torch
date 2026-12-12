"""Round BB (PREREGISTERED.md "Round BB"): broader books of the same seed-mean margin. E5 (top / bottom 1 of 23), B3
(percent rank > 1 - 3/23), B5 (> 1 - 5/23); size, hold 5 and per-capital accounting as e5_long.py, maker 0.0004 (taker
0.0010 printed). One arm = the seeds of the given out folders; FOLDS restricts the folds read (e.g. fold_007).
Usage: bb.py NAME FOLDS OUT [OUT ...]   (FOLDS: "all" or a comma list such as fold_000,fold_001)"""
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import sides
from e5_long import day_capital, show, stats
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

KEY = ["time", "coin"]
BOOKS = {"E5": None, "B3": 3, "B5": 5}


def book_sides(m, ts, k):
    """E5 (k None) as books_side.sides "split"; else percent rank within the timestamp > 1 - k/23, with the sign."""
    if k is None:
        return sides(m, ts, "split")
    cut = 1 - k / 23
    up = pd.Series(m).groupby(ts).rank(pct=True).to_numpy()
    down = pd.Series(-m).groupby(ts).rank(pct=True).to_numpy()
    return np.where((up > cut) & (m > 0), 1.0, np.where((down > cut) & (m < 0), -1.0, 0.0))


def main(name, folds_arg, *outs):
    runs, folds = runs_and_folds(*outs)
    if folds_arg != "all":
        folds = [f for f in folds if f in folds_arg.split(",")]
    cap = {b: {"maker": [], "taker": []} for b in BOOKS}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(KEY)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        for b, k in BOOKS.items():
            sd = book_sides(m, ts, k)
            for label, cost in (("maker", 0.0004), ("taker", 0.0010)):
                c, _, _ = day_capital(j, sd, s, rk, cost)
                cap[b][label].append(c.sort_index())
    print(f"== {name}: {len(runs)} seeds, folds {folds}", flush=True)
    for b in BOOKS:
        for label in ("maker", "taker"):
            show(f"{b}-{label[0]}", stats(cap[b][label]))


if __name__ == "__main__":
    main(*sys.argv[1:])
