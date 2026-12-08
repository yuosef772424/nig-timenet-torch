"""Round C1c (owner 2026-12-08, a description, no rule): each coin's profit when EVERY signal of the model is
traded, not only E5's top / bottom pick. Usage: c1c_per_coin.py Y365_OUT Y365B_OUT

The four seeds' decision probabilities are averaged (softmax per seed, then the mean). Two ways to trade every row:
- "argmax": long when p_long is the largest of (long, short, flat), short when p_short is, no trade when flat is;
- "sign": every row, long when margin = p_long - p_short > 0, else short.
A trade is held 5 bars (20 h); a new one opens every bar, so 5 overlap: a coin's "capital P&L" is its summed net
returns / 5 (one unit of capital per coin). Moves: "abs" the coin's own 5-bar return (what the decision head was
trained on), "rel" the return minus the 23-coin mean at the same time (what E5 is judged on). Costs per round trip:
maker 0.0004, taker 0.0016 (no sizing).
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import boot_ci
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

MAKER, TAKER, HOLD = 0.0004, 0.0016, 5


def probs(t):
    lg = t[[c for c in t.columns if "decision_logits" in c]].to_numpy()
    p = np.exp(lg - lg.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def table(df: pd.DataFrame, side_col: str, move: str):
    d = df[(df[side_col] != 0) & np.isfinite(df[move])].copy()
    d["g"] = d[side_col] * d[move]
    rows = []
    for coin, g in d.groupby("coin"):
        fold = g.groupby("fold")["g"].apply(lambda x: (x - MAKER).sum() / HOLD)
        rows.append({"coin": coin, "n": len(g), "long": (g[side_col] > 0).mean(), "hit": (g["g"] > 0).mean(),
                     "gross": g["g"].mean(), "cap_maker": (g["g"] - MAKER).sum() / HOLD,
                     "cap_taker": (g["g"] - TAKER).sum() / HOLD, "folds": int((fold > 0).sum()),
                     "nf": len(fold)})
    r = pd.DataFrame(rows).sort_values("cap_maker", ascending=False)
    print(f"== {side_col} / {move}: per coin (capital P&L = summed net / {HOLD}, in % of one unit over 3.5 years)")
    print("  coin        trades  long%   hit%  gross/trade  maker cap P&L  taker cap P&L  folds>0 (maker)")
    for _, x in r.iterrows():
        print(f"  {x['coin']:10s} {x['n']:6d} {x['long']:6.0%} {x['hit']:6.1%} {x['gross'] * 100:+10.3f}% "
              f"{x['cap_maker'] * 100:+12.1f}% {x['cap_taker'] * 100:+13.1f}%   {x['folds']}/{x['nf']}")
    g = d["g"].to_numpy()
    lo, hi = boot_ci(g)
    print(f"  ALL        {len(g):6d} {(d[side_col] > 0).mean():6.0%} {(g > 0).mean():6.1%} {g.mean() * 100:+10.3f}% "
          f"{r['cap_maker'].sum() * 100:+12.1f}% {r['cap_taker'].sum() * 100:+13.1f}% | gross/trade 90% CI "
          f"[{lo * 100:+.3f}, {hi * 100:+.3f}] (rows, not blocks: too narrow) | coins > 0 at maker "
          f"{int((r['cap_maker'] > 0).sum())}/{len(r)}, at taker {int((r['cap_taker'] > 0).sum())}/{len(r)}",
          flush=True)


def main(a, b):
    runs, folds = runs_and_folds(a, b)
    key = ["time", "coin"]
    parts = []
    for fi, fold in enumerate(folds):
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        p = np.mean([probs(t.set_index(key).reindex(idx).reset_index()) for t in tabs], axis=0)
        ts = j["time"].to_numpy()
        ab = fwd(j, HOLD)
        arg = p.argmax(1)
        parts.append(pd.DataFrame({
            "fold": fi, "coin": j["coin"].to_numpy(), "abs": ab, "rel": centred(ab, ts),
            "argmax": np.where(arg == 0, 1.0, np.where(arg == 1, -1.0, 0.0)),
            "sign": np.where(p[:, 0] - p[:, 1] > 0, 1.0, -1.0)}))
        print(f"== {fold}: rows {len(j)} argmax long {np.mean(arg == 0):.0%} short {np.mean(arg == 1):.0%} "
              f"flat {np.mean(arg == 2):.0%}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    for side_col in ("argmax", "sign"):
        for move in ("rel", "abs"):
            table(df, side_col, move)


if __name__ == "__main__":
    main(*sys.argv[1:3])
