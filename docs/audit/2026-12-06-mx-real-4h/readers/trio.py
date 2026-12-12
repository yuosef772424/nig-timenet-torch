"""Round TRIO (PREREGISTERED.md "Round TRIO"): A. E5 sized by the predicted range (SZR); B. model-free baselines MOM1 /
REV1 against E5 at equal size (E5eq); C. E5 with the perpetual funding paid and received (E5+F). Book only.
The panel frames' ``time`` is the decision close (``prediction_made_at``); a trade holds over (time, time + 20 h], so
it pays the settlements of its 5 rows (t, t + 4 h] (``funding_book.rates``).
Usage: trio.py NAME FOLDS FUND_DIR OUT [OUT ...]   (FOLDS: "all" or a comma list)"""
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import sides
from e5_long import day_capital, show, stats
from edge import fwd
from forest_merges import centred
from funding_book import rates
from read_r5 import load
from runs import runs_and_folds

KEY = ["time", "coin"]
K = 5
LINES = ["E5", "SZR", "E5eq", "MOM1", "REV1", "E5+F"]


def seed_mean(tabs, idx, col):
    return np.mean([t.set_index(KEY)[col].reindex(idx).to_numpy(float) for t in tabs], axis=0)


def funding_5(fund_dir, j):
    """Per row: the sum of the rates settled over the row's 5-bar hold (NaN-free; 0 where a coin has no file)."""
    t0, t1 = j["time"].min(), j["time"].max() + pd.Timedelta(hours=4 * K)
    grid = pd.date_range(t0, t1, freq="4h")
    f = rates(fund_dir, sorted(j["coin"].unique()), grid)
    f5 = f[::-1].rolling(K, min_periods=1).sum()[::-1]
    stacked = f5.stack()
    return stacked.reindex(pd.MultiIndex.from_frame(j[KEY])).fillna(0.0).to_numpy()


def main(name, folds_arg, fund_dir, *outs):
    runs, folds = runs_and_folds(*outs)
    if folds_arg != "all":
        folds = [f for f in folds if f in folds_arg.split(",")]
    cap = {ln: {"maker": [], "taker": []} for ln in LINES}
    drag = []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(seed_mean(tabs, idx, "y_close_difficulty"))
        r = np.abs(seed_mean(tabs, idx, "pred_high")) + np.abs(seed_mean(tabs, idx, "pred_low"))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, K), ts)
        r1 = j["ret_1d"].to_numpy(float)
        r1c = r1 - pd.Series(r1).groupby(ts).transform("mean").to_numpy()
        e5 = sides(m, ts, "split")
        mom = sides(r1c, ts, "split")
        f5 = funding_5(fund_dir, j)
        one = np.ones(len(j))
        books = {"E5": (e5, s, rk), "SZR": (e5, r, rk), "E5eq": (e5, one, rk), "MOM1": (mom, one, rk),
                 "REV1": (-mom, one, rk), "E5+F": (e5, s, rk - f5)}
        for ln, (sd, size, ret) in books.items():
            for label, cost in (("maker", 0.0004), ("taker", 0.0010)):
                c, _, _ = day_capital(j, sd, size, ret, cost)
                cap[ln][label].append(c.sort_index())
        fd, _, _ = day_capital(j, e5, s, -f5, 0.0)          # funding alone, per capital (sign: + = received)
        drag.append(fd.sort_index())
        print(f"== {fold}: rows {len(j)}, E5 trades {int((e5 != 0).sum())}, MOM1 trades {int((mom != 0).sum())}, "
              f"r>0 {np.mean(r > 0):.3f}, funding rows != 0 {np.mean(f5 != 0):.3f}", flush=True)
    print(f"== {name}: {len(runs)} seeds, folds {folds}", flush=True)
    for ln in LINES:
        for label in ("maker", "taker"):
            show(f"{ln}-{label[0]}"[:7].ljust(7), stats(cap[ln][label]))
    fdp = pd.concat(drag)
    print(f"  funding alone (E5 sizes, per capital): day mean {fdp.mean() * 100:+.4f}%  (E5 maker day mean "
          f"{pd.concat(cap['E5']['maker']).mean() * 100:+.4f}%)", flush=True)
    e = pd.concat(cap["E5"]["maker"])
    for b in ("MOM1", "REV1"):
        x = pd.concat(cap[b]["maker"]).reindex(e.index)
        print(f"  corr(E5, {b}) day P&L {e.corr(x):+.3f}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
