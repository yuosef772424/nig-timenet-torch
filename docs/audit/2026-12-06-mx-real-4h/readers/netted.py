"""Round 17i (PREREGISTERED.md, "Round 17i", v2 after its amendment): E and K (17e) held in units, netted per coin
and bar, marked to market bar by bar, against the per-trade book. Usage: netted.py A_OUT B_OUT [DAYS.parquet]"""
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


def grid(j, v, fill=0.0):
    p = pd.DataFrame({"t": j["time"].to_numpy(), "c": j["coin"].to_numpy(), "v": v}).pivot_table(
        index="t", columns="c", values="v", aggfunc="sum")
    full = pd.date_range(p.index.min(), p.index.max() + pd.Timedelta(hours=4 * 21), freq="4h")
    return p.reindex(full).fillna(fill)


def marked(j, side, s, k, fk, rel):
    """(day gross marked to market, day flows netted, day flows per trade, mean gross exposure of the coin legs)."""
    w = np.clip(s.mean() / s, 0.2, 5.0)
    ok = (side != 0) & np.isfinite(fk)
    a = grid(j, np.where(ok, side * w * 5 / k, 0.0))                     # signed entry notional
    r = grid(j, j["y_ret"].to_numpy(), np.nan).reindex(columns=a.columns).fillna(0.0)
    p = (1 + r).cumprod().shift(1).fillna(1.0)                            # price before the bar's move
    dp = p.shift(-1) - p                                                  # the bar's price change
    bar = (a / p).rolling(k, min_periods=1).sum().mul(dp).sum(axis=1)
    if rel:
        v = grid(j, np.isfinite(fk).astype(float)).reindex(columns=a.columns).fillna(0.0)
        hedge = v.div(v.sum(axis=1).replace(0, np.nan), axis=0).mul(a.sum(axis=1), axis=0).fillna(0.0) / p
        bar = bar - hedge.rolling(k, min_periods=1).sum().mul(dp).sum(axis=1)
    held = (a / p).rolling(k, min_periods=1).sum() * p                   # the coin legs' value held
    live = a.index <= pd.Timestamp(j["time"].max())
    expo = float(held.abs().sum(axis=1)[live].mean())
    exits = (a / p).shift(k).fillna(0.0) * p                              # each trade's value k bars later
    day = a.index.floor("D")
    net = (a - exits).abs().sum(axis=1).groupby(day).sum()
    per = (a.abs() + exits.abs()).sum(axis=1).groupby(day).sum()
    return bar.groupby(day).sum(), net, per, expo


def main(a, b, save=None):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    day, tot = {}, {}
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
        for k in HOLDS:
            fk = fwd(j, k)
            for rel in (True, False):
                rk = centred(fk, ts) if rel else fk
                for name, sd in books.items():
                    base = f"{name}{k}_{'rel' if rel else 'abs'}"
                    g, net, pt, ex = marked(j, sd, s, k, fk, rel)
                    tg = day_pnl(j, sd, s, rk, 0.0) * 5 / k
                    day.setdefault(f"{base}_trade_gross", []).append(tg)
                    day.setdefault(f"{base}_mark_gross", []).append(g)
                    for c in (RT, TAKER):
                        day.setdefault(f"{base}_trade_{c}", []).append(day_pnl(j, sd, s, rk, c) * 5 / k)
                        cost = net.reindex(g.index, fill_value=0.0) * c / 2
                        day.setdefault(f"{base}_mark_net_{c}", []).append(g - cost)
                    t0 = tot.setdefault(base, [0.0, 0.0, 0.0, 0.0, 0.0])
                    for i, x in enumerate((tg.sum(), g.sum(), net.sum(), pt.sum(), ex / len(folds))):
                        t0[i] += float(x)
        print(f"== {fold}: E {(books['E'] != 0).sum()} K {(books['K'] != 0).sum()}", flush=True)
    print("== pooled (trade = per-trade book, P&L on the entry day; mark = held in units, marked bar by bar, cost "
          "on the net flow per coin and bar)")
    for k in day:
        line(k, day[k])
    if save:
        rows = [pd.DataFrame({"key": k, "fold": f, "day": v.index, "pnl": v.to_numpy()})
                for k, vs in day.items() for f, v in enumerate(vs)]
        pd.concat(rows).to_parquet(save)
    for k, (tg, g, net, pt, ex) in tot.items():
        print(f"  check {k:8s} marked / per-trade gross {g / tg:.3f} | turnover netted / per-trade {net / pt:.3f}"
              f" | mean gross exposure {ex:.2f} units")


if __name__ == "__main__":
    main(*sys.argv[1:4])
