"""Round 17i (PREREGISTERED.md, "Round 17i"): E and K (17e) as a netted portfolio, against the per-trade book.
Usage: netted.py A_OUT B_OUT (seeds 0 / 1 from A, 2 / 3 from B; pass OUT OUT for a two-seed study)"""
import glob
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, margin
from books_side import day_pnl, sides
from edge import fwd
from ens_books import line
from ens_filters import conviction
from forest_merges import TAKER, centred
from read_r5 import load

HOLDS = (5, 10, 20)


def grid(j, v):
    """time x coin matrix on the full 4 h grid of the fold (missing rows are 0)."""
    p = pd.DataFrame({"t": j["time"].to_numpy(), "c": j["coin"].to_numpy(), "v": v}).pivot_table(
        index="t", columns="c", values="v", aggfunc="sum")
    full = pd.date_range(p.index.min(), p.index.max(), freq="4h")
    return p.reindex(full).fillna(0.0)


def netted(j, side, s, k, rel):
    """Day P&L (gross, cost per unit of half round trip) of the netted book, and its turnover."""
    w = np.clip(s.mean() / s, 0.2, 5.0)
    entry = grid(j, np.where(side != 0, w * side, 0.0))
    pos = entry.rolling(k, min_periods=1).sum() * 5 / k
    r = pd.DataFrame({"t": j["time"].to_numpy(), "c": j["coin"].to_numpy(), "r": j["y_ret"].to_numpy()})
    rr = r.pivot_table(index="t", columns="c", values="r").reindex(pos.index)
    if rel:
        rr = rr.sub(rr.mean(axis=1), axis=0)
    rr = rr.reindex(columns=pos.columns).fillna(0.0)
    bar = (pos * rr).sum(axis=1)
    turn = pos.diff().fillna(pos).abs().sum(axis=1) + 0.0
    turn.iloc[-1] += pos.iloc[-1].abs().sum()          # close what is open at the fold's end
    day = pos.index.floor("D")
    return bar.groupby(day).sum(), turn.groupby(day).sum()


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    day, turns = {}, {}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        per = [t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs]
        ts = j["time"].to_numpy()
        m = np.mean(per, axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        side = sides(m, ts, "split")
        books = {"E": side, "K": np.where(conviction(m, side, j["time"]), side, 0.0)}
        w = np.clip(s.mean() / s, 0.2, 5.0)
        for k in HOLDS:
            fk = fwd(j, k)
            for rel in (True, False):
                rk = centred(fk, ts) if rel else fk
                tag = "rel" if rel else "abs"
                for name, sd in books.items():
                    base = f"{name}{k}_{tag}"
                    ok = (sd != 0) & np.isfinite(rk)
                    per_trade_turn = float((w[ok] * 2 * 5 / k).sum())
                    g, tn = netted(j, sd, s, k, rel)
                    day.setdefault(f"{base}_trade_gross", []).append(day_pnl(j, sd, s, rk, 0.0) * 5 / k)
                    day.setdefault(f"{base}_net_gross", []).append(g)
                    for c in (RT, TAKER):
                        day.setdefault(f"{base}_trade_{c}", []).append(day_pnl(j, sd, s, rk, c) * 5 / k)
                        day.setdefault(f"{base}_net_{c}", []).append(g - tn * c / 2)
                    turns.setdefault(base, []).append((float(tn.sum()), per_trade_turn))
        print(f"== {fold}: E {(books['E'] != 0).sum()} K {(books['K'] != 0).sum()}", flush=True)
    print("== pooled (per-trade book vs netted portfolio; cost = round trip per trade, half per unit traded netted)")
    for k in day:
        line(k, day[k])
    for k, v in turns.items():
        net, tr = map(sum, zip(*v, strict=True))
        print(f"  turnover {k:10s} netted / per-trade {net / tr:.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
