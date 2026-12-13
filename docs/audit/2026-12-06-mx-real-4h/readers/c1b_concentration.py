"""Round C1b (PREREGISTERED.md, "Round C1b", owner 2026-12-08): how concentrated is E5's profit, by coin and by day?
E5 = round 17d's book: the four seeds' margins averaged, split (top / bottom 2.5 % of the timestamp), 5-bar hold on
the centred move, model sizing, maker 0.0004. Usage: c1b_concentration.py Y365_OUT Y365B_OUT
1. each coin's trades, net P&L and share of the total;
2. E5 without the 5 coins with the largest net P&L over all folds (picked with hindsight, the worst case):
   "cut" removes their trades, "rerank" lets the book pick among the other 18 coins;
3. E5 on its days without the best 5 % of days, and without the worst 5 %;
4. the share of the best 10 days in the total P&L.
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin
from books_side import sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds


def trades(j, side, s, rk):
    """One row per trade: day, fold, coin, net P&L (the sizing and cost of books_side.day_pnl)."""
    w = np.clip(s.mean() / s, 0.2, 5.0)
    sel = (side != 0) & np.isfinite(rk)
    return pd.DataFrame({"day": j["time"].dt.floor("D").to_numpy()[sel], "coin": j["coin"].to_numpy()[sel],
                         "pnl": w[sel] * (side[sel] * rk[sel] - RT)})


def line(name, t: pd.DataFrame, folds):
    d = t.groupby(["fold", "day"])["pnl"].sum()
    per = [d.loc[f] for f in folds if f in d.index.get_level_values(0)]
    v = d.to_numpy()
    lo, hi = boot_ci(v)
    print(f"  {name:22s} {v.mean() * 100:+.3f}%/day [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(p.mean() > 0 for p in per)}/{len(folds)} | total {v.sum() * 100:+.1f}% on {len(v)} days | per fold "
          + " ".join(f"{p.mean() * 100:+.2f}" for p in per), flush=True)
    return d


def days_line(name, v: np.ndarray):
    lo, hi = boot_ci(v)
    print(f"  {name:22s} {v.mean() * 100:+.3f}%/day [90% {lo * 100:+.3f}, {hi * 100:+.3f}] days {len(v)} "
          f"total {v.sum() * 100:+.1f}% | days > 0 {np.mean(v > 0):.1%}")


def main(a, b):
    runs, folds = runs_and_folds(a, b)
    key = ["time", "coin"]
    frames = []
    for fi, fold in enumerate(folds):
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        frames.append((fi, j, m, s, centred(fwd(j, 5), j["time"].to_numpy())))
    fold_ids = [f[0] for f in frames]
    base = pd.concat([trades(j, sides(m, j["time"].to_numpy(), "split"), s, rk).assign(fold=fi)
                      for fi, j, m, s, rk in frames])
    print("== 1. per coin (all folds): trades, net P&L sum (sized, % of 1 unit), share of E5's total")
    c = base.groupby("coin")["pnl"].agg(["count", "sum"]).sort_values("sum", ascending=False)
    tot = c["sum"].sum()
    for coin, r in c.iterrows():
        print(f"  {coin:10s} trades {int(r['count']):5d} P&L {r['sum'] * 100:+8.1f}% share {r['sum'] / tot:+6.1%}")
    top5 = list(c.index[:5])
    print(f"  top 5 coins {top5}: {c['sum'].iloc[:5].sum() / tot:.0%} of the total; coins > 0: "
          f"{int((c['sum'] > 0).sum())}/{len(c)}")
    print("== 2. E5 without the top 5 coins (chosen with hindsight on all folds)")
    line("E5", base, fold_ids)
    line("E5 no-top5 cut", base[~base["coin"].isin(top5)], fold_ids)
    rer = []
    for fi, j, m, s, rk in frames:
        keep = ~j["coin"].isin(top5).to_numpy()
        jj = j[keep].reset_index(drop=True)
        rer.append(trades(jj, sides(m[keep], jj["time"].to_numpy(), "split"), s[keep], rk[keep]).assign(fold=fi))
    line("E5 no-top5 rerank", pd.concat(rer), fold_ids)
    print("== 3-4. by day (E5's days pooled over the folds)")
    v = base.groupby(["fold", "day"])["pnl"].sum().to_numpy()
    k = max(1, int(round(0.05 * len(v))))
    o = np.sort(v)
    days_line("all days", v)
    days_line(f"without best 5% ({k} d)", o[:-k])
    days_line(f"without worst 5% ({k} d)", o[k:])
    days_line("without both", o[k:-k])
    best10 = o[-10:].sum()
    print(f"  best 10 days: {best10 * 100:+.1f}% = {best10 / v.sum():.0%} of the total {v.sum() * 100:+.1f}% "
          f"({len(v)} days); worst 10 days {o[:10].sum() * 100:+.1f}%")
    print("== 5. information (added after the pre-registration, counted for nothing)")
    coins = sorted(base["coin"].unique())
    rng = np.random.default_rng(0)
    means = []
    for _ in range(40):
        drop = set(rng.choice(coins, 5, replace=False))
        parts = []
        for fi, j, m, s, rk in frames:
            keep = ~j["coin"].isin(drop).to_numpy()
            jj = j[keep].reset_index(drop=True)
            parts.append(trades(jj, sides(m[keep], jj["time"].to_numpy(), "split"), s[keep], rk[keep]).assign(fold=fi))
        means.append(pd.concat(parts).groupby(["fold", "day"])["pnl"].sum().mean())
    q = np.quantile(means, [0.05, 0.5, 0.95])
    print(f"  rerank without 5 RANDOM coins (40 draws): mean day 5% {q[0] * 100:+.3f} median {q[1] * 100:+.3f} "
          f"95% {q[2] * 100:+.3f}; share of draws > 0 {np.mean(np.array(means) > 0):.0%}")
    cf = base.groupby(["fold", "coin"])["pnl"].sum().unstack(fill_value=0.0)
    plus, minus = [], []
    for k in range(1, len(cf)):
        past_ok = cf.iloc[:k].sum() > 0
        plus.append(cf.iloc[k][past_ok].sum())
        minus.append(cf.iloc[k][~past_ok].sum())
        rho = cf.iloc[k].corr(cf.iloc[:k].sum(), method="spearman")
        print(f"  fold {cf.index[k]}: coins profitable in earlier folds {int(past_ok.sum())} earn "
              f"{plus[-1] * 100:+.1f}%, the others {minus[-1] * 100:+.1f}% | rank corr with the past {rho:+.2f}")
    print(f"  causal coin choice, folds 1-6: past-profitable coins {sum(plus) * 100:+.1f}%, the others "
          f"{sum(minus) * 100:+.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:3])
