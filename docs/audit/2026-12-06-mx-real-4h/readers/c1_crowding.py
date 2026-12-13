"""Round C1 (PREREGISTERED.md, "Round C1"): does the adopted book (E5 split, the four Y365 seeds averaged) earn
more than plain public rules? No training. Usage: c1_crowding.py Y365_OUT Y365B_OUT

Rule books are built exactly like E5 (split: the top 2.5 % of the timestamp long, the bottom 2.5 % short, 5-bar hold
on the cross-sectionally centred move, maker 0.0004), ranked by a rule instead of the margin. Each rule's sign
(continuation or reversal) is chosen per fold on that fold's VAL frame, never on TEST. Rules sized by the realized
30-bar sd; E5 is printed with its own (model) sizing and with the same realized-sd sizing.
"""
import sys

import numpy as np
import pandas as pd
from books_r11 import RT, boot_ci, margin
from books_side import day_pnl, sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

RULES = ("r1", "r6", "r30", "asym", "vol30")
FUND_HOURS = (0, 8, 16)


def past(f: pd.DataFrame) -> pd.DataFrame:
    """Per row, from bars closed by the row's time only: past 1 / 6 / 30-bar log returns and the 30-bar sd
    (y_ret of row i is the bar AFTER time i, so row i sees y_ret of rows < i; NaN across a gap)."""
    out = pd.DataFrame(index=f.index, columns=["r1", "r6", "r30", "sd30"], dtype=float)
    for _, g in f.groupby("coin"):
        g = g.sort_values("time")
        h = g["time"].to_numpy().astype("datetime64[h]").astype(np.int64)
        lr = pd.Series(np.log1p(g["y_ret"].to_numpy()))
        gap = pd.Series(np.r_[False, np.diff(h) != 4]).cumsum()      # a new block after a gap
        prev = lr.groupby(gap).shift(1)
        res = {}
        for n, name in ((1, "r1"), (6, "r6"), (30, "r30")):
            res[name] = prev.groupby(gap).rolling(n, min_periods=n).sum().reset_index(level=0, drop=True)
        res["sd30"] = prev.groupby(gap).rolling(30, min_periods=20).std().reset_index(level=0, drop=True)
        for k, v in res.items():
            out.loc[g.index, k] = v.to_numpy()
    return out


def rule_scores(f: pd.DataFrame, p: pd.DataFrame) -> dict:
    return {"r1": p["r1"].to_numpy(), "r6": p["r6"].to_numpy(), "r30": p["r30"].to_numpy(),
            "asym": f["asym"].to_numpy(dtype=float), "vol30": p["sd30"].to_numpy()}


def sized_pnl(j, side, s, rk):
    s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s))
    return day_pnl(j, side, s, rk, RT)


def val_sign(fv: pd.DataFrame, sc: np.ndarray) -> float:
    ts = fv["time"].to_numpy()
    rk = centred(fwd(fv, 5), ts)
    side = sides(np.nan_to_num(sc, nan=0.0) - 0.0, ts, "split")
    ok = (side != 0) & np.isfinite(rk)
    return 1.0 if np.nanmean(side[ok] * rk[ok]) >= 0 else -1.0


def centre(sc, ts):
    return sc - pd.Series(sc).groupby(ts).transform("mean").to_numpy()


def summary(name, per_fold):
    v = pd.concat(per_fold)
    lo, hi = boot_ci(v.to_numpy())
    fm = [f.mean() for f in per_fold]
    print(f"  {name:12s} {v.mean() * 100:+.3f}%/day [90% {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(x > 0 for x in fm)}/{len(fm)} | per fold " + " ".join(f"{x * 100:+.3f}" for x in fm), flush=True)
    return v


def spanning(e: pd.Series, rules: dict, n=2000, block=10, seed=0):
    """OLS of E5's day P&L on the rule books' day P&L (days E5 traded; a missing rule day = 0): alpha with a
    moving-block bootstrap 90 % CI, R^2, and alpha as a share of E5's mean."""
    x = pd.concat(rules, axis=1).reindex(e.index).fillna(0.0)
    X = np.column_stack([np.ones(len(x)), x.to_numpy()])
    y = e.to_numpy()

    def fit(idx):
        b, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        return b
    b = fit(np.arange(len(y)))
    resid = y - X @ b
    r2 = 1 - resid.var() / y.var()
    rng = np.random.default_rng(seed)
    starts = np.arange(len(y) - block + 1)
    al = []
    for _ in range(n):
        idx = np.concatenate([np.arange(s, s + block) for s in rng.choice(starts, len(y) // block + 1)])[:len(y)]
        al.append(fit(idx)[0])
    lo, hi = np.quantile(al, [0.05, 0.95])
    print(f"  alpha {b[0] * 100:+.3f}%/day [90% {lo * 100:+.3f}, {hi * 100:+.3f}] = {b[0] / y.mean():.0%} of E5's "
          f"mean | R^2 {r2:.3f} | betas " + " ".join(f"{k} {v:+.2f}" for k, v in zip(x.columns, b[1:], strict=True)))


def main(a, b):
    runs, folds = runs_and_folds(a, b)
    key = ["time", "coin"]
    day = {}
    hours, corr = [], []
    for fi, fold in enumerate(folds):
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[key])
        m = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        p = past(j)
        sd = p["sd30"].to_numpy()
        side = sides(m, ts, "split")
        day.setdefault("E5", []).append(day_pnl(j, side, s, rk, RT))
        day.setdefault("E5_sd", []).append(sized_pnl(j, side, sd, rk))
        o, seed = runs[0]
        fv = pd.read_parquet(f"{o}/{fold}_seed_{seed}/panel_frame_val.parquet").reset_index(drop=True)
        fv["time"] = pd.to_datetime(fv["time"])
        pv = past(fv)
        vs = rule_scores(fv, pv)
        signs = {}
        for name, sc in rule_scores(j, p).items():
            sg = val_sign(fv, centre(vs[name], fv["time"].to_numpy()))
            signs[name] = sg
            rside = sides(np.nan_to_num(sg * centre(sc, ts), nan=0.0), ts, "split")
            day.setdefault(name, []).append(sized_pnl(j, rside, sd, rk))
        ok = np.isfinite(p["r6"].to_numpy())
        corr.append({n: pd.Series(m[ok]).corr(pd.Series(centre(sc, ts)[ok]), method="spearman")
                     for n, sc in rule_scores(j, p).items()})
        taken = (side != 0) & np.isfinite(rk)
        hours.append(pd.DataFrame({"h": pd.to_datetime(ts[taken]).hour, "fold": fi,
                                   "pnl": side[taken] * rk[taken] - RT}))
        print(f"== {fold}: rows {len(j)} E trades {int((side != 0).sum())} VAL signs "
              + " ".join(f"{k} {'+' if v > 0 else '-'}" for k, v in signs.items())
              + " | margin rank corr " + " ".join(f"{k} {v:+.2f}" for k, v in corr[-1].items()), flush=True)
    print("== 1. books at maker, 5-bar hold (rule signs from VAL)")
    out = {k: summary(k, v) for k, v in day.items()}
    best = max(RULES, key=lambda r: out[r].mean())
    print(f"  best rule {best}: {out[best].mean() / out['E5'].mean():.0%} of E5's mean day "
          f"({out[best].mean() / out['E5_sd'].mean():.0%} of E5 at the same sizing)")
    print("== 2. spanning: E5 day P&L on every rule book")
    spanning(out["E5"], {r: out[r] for r in RULES})
    spanning(out["E5_sd"], {r: out[r] for r in RULES})
    print("== 3. trend over the folds (slope of the fold means per fold, t over the 7 folds)")
    for k in ("E5", best):
        fm = np.array([f.mean() for f in day[k]])
        x = np.arange(len(fm))
        slope, icpt = np.polyfit(x, fm, 1)
        res = fm - (slope * x + icpt)
        se = np.sqrt(res.var(ddof=2) / ((x - x.mean()) ** 2).sum())
        print(f"  {k:8s} slope {slope * 100:+.4f}%/day per fold, t {slope / se:+.2f}; first half "
              f"{fm[:3].mean() * 100:+.3f} last half {fm[4:].mean() * 100:+.3f}")
    print("== 4. E5 gross-net per trade by decision hour (UTC); funding settles at 00 / 08 / 16")
    hh = pd.concat(hours)
    g = hh.groupby("h")["pnl"].agg(["mean", "count", "sum"])
    g["share"] = g["sum"] / g["sum"].sum()
    for h, r in g.iterrows():
        print(f"  {h:02d}h {r['mean'] * 100:+.3f}% n {int(r['count'])} share of P&L {r['share']:.0%}"
              + (" (funding)" if h in FUND_HOURS else ""))
    fund = hh["h"].isin(FUND_HOURS)
    print(f"  funding hours {hh.loc[fund, 'pnl'].sum() / hh['pnl'].sum():.0%} of P&L on {fund.mean():.0%} of trades")
    print("== margin rank correlation with each rule (mean over folds)")
    print("  " + " ".join(f"{k} {np.mean([c[k] for c in corr]):+.3f}" for k in RULES))


if __name__ == "__main__":
    main(*sys.argv[1:3])
