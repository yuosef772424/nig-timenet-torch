"""Round 17l (PREREGISTERED.md, "Round 17l"): hold while the model agrees (dynamic exit) on the four-seed ensemble.
Usage: dynamic.py A_OUT B_OUT"""
import glob
import sys

import numpy as np
import pandas as pd
from account import block_ci, drawdown
from books_r11 import RT, margin
from books_side import sides
from combo import vol_target
from ens_filters import conviction
from forest_merges import TAKER
from read_r5 import load

MAX_HOLD = 30


def mat(j, v, idx, cols, fill):
    p = pd.DataFrame({"t": j["time"].to_numpy(), "c": j["coin"].to_numpy(), "v": v}).pivot_table(
        index="t", columns="c", values="v", aggfunc="first")
    return p.reindex(index=idx, columns=cols).to_numpy(dtype=float, na_value=fill) if len(p) else None


def simulate(entry, keep, w, r, rbar, rel, cap=MAX_HOLD):
    """Per coin state machine. Returns per-bar P&L (gross), per-bar flows, per-bar gross exposure, holds, trade P&Ls."""
    n, c = entry.shape
    pnl, flow, expo = np.zeros(n), np.zeros(n), np.zeros(n)
    holds, trades = [], []
    for k in range(c):
        v, age, tp = 0.0, 0, 0.0                                   # signed value held, bars held, trade P&L
        for t in range(n):
            if v != 0.0:
                if age >= cap or keep[t, k] * np.sign(v) <= 0 or (entry[t, k] != 0 and entry[t, k] != np.sign(v)):
                    flow[t] += abs(v)
                    holds.append(age)
                    trades.append(tp)
                    v, age, tp = 0.0, 0, 0.0
            if v == 0.0 and entry[t, k] != 0:
                v = entry[t, k] * w[t, k]
                flow[t] += abs(v)
            if v != 0.0:
                x = v * ((r[t, k] - rbar[t]) if rel else r[t, k])
                pnl[t] += x
                tp += x
                expo[t] += abs(v)
                v *= 1 + r[t, k]
                age += 1
        if v != 0.0:
            flow[n - 1] += abs(v)
            holds.append(age)
            trades.append(tp)
    return pnl, flow, expo, holds, trades


def report(name, series, extra=""):
    pooled = pd.concat(series)
    lo, hi = block_ci(series)
    dd = drawdown(pooled.to_numpy())
    month = pooled.groupby(pd.to_datetime(pooled.index).to_period("M")).sum()
    print(f"  {name:22s} day {pooled.mean() * 100:+.3f}% [block90 {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(s.mean() > 0 for s in series)}/{len(series)} | year {pooled.mean() * 365 * 100:+.0f}% maxDD "
          f"{dd * 100:.1f}% Calmar {pooled.mean() * 365 / dd:.2f} | worst month {month.min() * 100:+.1f}%{extra}",
          flush=True)


def main(a, b):
    runs = [(o, s) for o, s in ((a, 0), (a, 1), (b, 2), (b, 3)) if glob.glob(f"{o}/fold_*_seed_{s}")]
    folds = sorted({d.split("/")[-1].split("_seed_")[0] for d in glob.glob(f"{a}/fold_*_seed_0")})
    key = ["time", "coin"]
    res = {}
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        ix = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(ix).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(ix).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        side = sides(m, ts, "split")
        kside = np.where(conviction(m, side, j["time"]), side, 0.0)
        pct = pd.Series(m).groupby(ts).rank(pct=True).to_numpy()
        idx = pd.date_range(j["time"].min(), j["time"].max(), freq="4h")
        cols = sorted(j["coin"].unique())
        w = mat(j, np.clip(s.mean() / s, 0.2, 5.0), idx, cols, 0.0)
        r = mat(j, j["y_ret"].to_numpy(), idx, cols, np.nan)
        rbar = np.nanmean(np.where(np.isfinite(r), r, np.nan), axis=1)
        rbar = np.where(np.isfinite(rbar), rbar, 0.0)
        r = np.where(np.isfinite(r), r, 0.0)
        keeps = {"0": mat(j, np.sign(m), idx, cols, 0.0),
                 "20": mat(j, np.where(pct > 0.8, 1.0, np.where(pct <= 0.2, -1.0, 0.0)), idx, cols, 0.0)}
        for ename, ent in (("D", side), ("DK", kside)):
            e = mat(j, ent, idx, cols, 0.0)
            for kname, kp in keeps.items():
                for rel in (True, False):
                    name = f"{ename}{kname}_{'rel' if rel else 'abs'}"
                    pnl, flow, expo, holds, trades = simulate(e, kp, w, r, rbar, rel)
                    day = pd.Index(idx).floor("D")
                    d = res.setdefault(name, {"g": [], "f": [], "e": [], "h": [], "tr": []})
                    d["g"].append(pd.Series(pnl, idx).groupby(day).sum())
                    d["f"].append(pd.Series(flow, idx).groupby(day).sum())
                    d["e"].append(expo.mean())
                    d.setdefault("ex", []).append(expo)
                    d["h"] += holds
                    d["tr"] += trades
        print(f"== {fold}: E {(side != 0).sum()} K {(kside != 0).sum()}", flush=True)
    print("== pooled, per capital (day P&L / mean gross exposure of the coin legs); D0 = hold while the margin keeps "
          "its sign, D20 = while in the outer 20 %; K = entries from K only")
    for name, d in res.items():
        ex = float(np.mean(d["e"]))
        h, tr = np.array(d["h"]), np.array(d["tr"])
        traded = sum(f.sum() for f in d["f"]) / 2                     # about the entry notional
        xs = np.concatenate(d["ex"])
        info = (f" | exposure {ex:.2f} trades {len(h)} hold {h.mean():.1f} bars (max-hold share "
                f"{(h >= MAX_HOLD).mean():.2f}) gross/notional {tr.sum() / traded * 100:+.3f}% | exposure p95 / max "
                f"{np.quantile(xs, 0.95) / ex:.2f} / {xs.max() / ex:.2f} x mean")
        for c in (RT, TAKER):
            net = [(g - f * c / 2) / ex for g, f in zip(d["g"], d["f"], strict=True)]
            report(f"{name}_{c}", net, info if c == RT else "")
            pooled = pd.concat(net)
            vt = vol_target(pooled.reset_index(drop=True))
            sizes = np.cumsum([0] + [len(x) for x in net])
            report(f"V({name}_{c})", [pd.Series(vt.iloc[sizes[i]:sizes[i + 1]].to_numpy(), index=x.index)
                                      for i, x in enumerate(net)])


if __name__ == "__main__":
    main(*sys.argv[1:3])
