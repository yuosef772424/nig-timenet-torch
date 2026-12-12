"""Lab runner: walk-forward over the seven TEST windows of the WD folds (folds 0-6), one model / target / loss per call.
Prints per fold: rank IC (Spearman per timestamp, mean) and an E5-like book; pooled: the book's day mean, SR / day,
folds > 0, and appends one row to lab/trials.csv (every trial is counted: the DSR lesson of Round PBO).
The book: at every 4 h decision close, long the top-k and short the bottom-k coins by prediction, held h bars, P&L the
timestamp-centred forward return of each leg - 0.0004 round trip (maker); each cohort uses 1 / h of the capital.
Fold 7 (2026-06-24 .. 2026-09-25) is HELD OUT: --holdout prints it, and is for a pre-registered check only.
Usage: python lab/run.py --model ridge|lgbm|mlp|rule --target rank --h 5 [--feats all|raw|cs] [--loss mse] [--k 1]
       [--halflife D] (rule: --param name=m6 sign=1)
       [--param key=value ...] [--note text] [--holdout]"""
import argparse
import csv
import os
import sys
import time as _time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build, feature_columns, target  # noqa: E402
from models import MODELS  # noqa: E402

FIRST_TEST = ["2023-01-11", "2023-07-10", "2024-01-06", "2024-07-04", "2024-12-31", "2025-06-29", "2025-12-26"]
FOLD7 = ("2026-06-24", "2026-09-26")
SPAN, EMBARGO, COST = pd.Timedelta("180D"), pd.Timedelta("2D"), 0.0004
TRIALS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trials.csv")


def windows(holdout):
    w = [(pd.Timestamp(s), pd.Timestamp(s) + SPAN) for s in FIRST_TEST]
    return w + ([(pd.Timestamp(FOLD7[0]), pd.Timestamp(FOLD7[1]))] if holdout else [])


def rank_ic(pred, y, t):
    df = pd.DataFrame({"p": pred, "y": y, "t": t}).dropna()
    r = df.groupby("t")[["p", "y"]].rank()
    r["t"] = df["t"]
    return float(r.groupby("t").apply(lambda g: g["p"].corr(g["y"]), include_groups=False).mean())


def book_days(pred, d, h, k):
    """Per-capital day P&L of the long-top-k / short-bottom-k book (centred forward returns, maker cost)."""
    df = pd.DataFrame({"t": d["time"].to_numpy(), "p": pred, "y": d[f"fwd{h}"].to_numpy()}).dropna()
    df["yc"] = df["y"] - df.groupby("t")["y"].transform("mean")
    df["r"] = df.groupby("t")["p"].rank(method="first")
    n = df.groupby("t")["p"].transform("count")
    long_, short = df[df["r"] > n - k], df[df["r"] <= k]
    coh = (long_.groupby("t")["yc"].mean() - short.groupby("t")["yc"].mean()) / 2 - COST
    return (coh / h).groupby(coh.index.floor("D")).sum()


def profile(pred, d, h, k):
    """The book's trades: each leg's P&L, the share of longs in the top momentum decile (m6 inside the timestamp),
    and the top-5 coins' share of the summed P&L (as Round ALPHAATTR, unsized)."""
    df = pd.DataFrame({"t": d["time"].to_numpy(), "coin": d["coin"].to_numpy(), "p": pred,
                       "y": d[f"fwd{h}"].to_numpy(), "m6": d["m6_cs"].to_numpy()}).dropna()
    df["yc"] = df["y"] - df.groupby("t")["y"].transform("mean")
    df["r"] = df.groupby("t")["p"].rank(method="first")
    n = df.groupby("t")["p"].transform("count")
    df["side"] = np.where(df["r"] > n - k, 1, np.where(df["r"] <= k, -1, 0))
    tr = df[df["side"] != 0].assign(pnl=lambda x: x["side"] * x["yc"] - COST)
    lg, sh = tr[tr["side"] > 0], tr[tr["side"] < 0]
    by = tr.groupby("coin")["pnl"].sum().sort_values(ascending=False)
    return (f"long {lg['pnl'].mean() * 100:+.3f} % (top-decile momentum {np.mean(lg['m6'] > 0.9):.2f}) short "
            f"{sh['pnl'].mean() * 100:+.3f} % (bottom-decile {np.mean(sh['m6'] <= 0.1):.2f}) | long share of sum "
            f"{lg['pnl'].sum() / tr['pnl'].sum():+.2f} | top-5 coins {by.head(5).sum() / by.sum():+.2f} "
            f"({', '.join(c.replace('USDT', '') for c in by.head(5).index)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ridge", choices=sorted(MODELS))
    ap.add_argument("--target", default="rank", choices=["ret", "rank", "vol", "sign"])
    ap.add_argument("--h", type=int, default=5)
    ap.add_argument("--feats", default="all", choices=["all", "raw", "cs"])
    ap.add_argument("--loss", default="mse")
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--halflife", type=float, default=0.0, help="recency weight half-life in days (0 = none)")
    ap.add_argument("--param", nargs="*", default=[])
    ap.add_argument("--note", default="")
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--profile", action="store_true", help="print the trades' profile over folds 0-6")
    a = ap.parse_args()
    kw = {}
    for p in a.param:
        key, val = p.split("=", 1)
        try:
            kw[key] = float(val) if "." in val or "e" in val else int(val)
        except ValueError:
            kw[key] = val
    if a.model == "mlp":
        kw.setdefault("loss", "bce" if a.target == "sign" else a.loss)
    if a.model == "lgbm" and a.target == "sign":
        kw.setdefault("objective", "binary")
    t0 = _time.time()
    d = build()
    cols = feature_columns(d, a.feats)
    d = d.assign(y=target(d, a.target, a.h))
    days, ics, preds = [], [], []
    for i, (lo, hi) in enumerate(windows(a.holdout)):
        tr = d[(d["time"] + a.h * pd.Timedelta(hours=4) < lo - EMBARGO) & d["y"].notna()]
        te = d[(d["time"] >= lo) & (d["time"] < hi) & d[f"fwd{a.h}"].notna()]
        w = None
        if a.halflife > 0:
            age = (lo - tr["time"]).dt.total_seconds().to_numpy() / 86400
            w = 0.5 ** (age / a.halflife)
        m = MODELS[a.model](**kw)
        if a.model == "rule":
            m.col = cols.index(m.name)
        m = m.fit(tr[cols].to_numpy(np.float64), tr["y"].to_numpy(), tr["time"].to_numpy(), w)
        p = m.predict(te[cols].to_numpy(np.float64))
        ic = rank_ic(p, te["y"].to_numpy(), te["time"].to_numpy())
        bd = book_days(p, te, a.h, a.k)
        tag = "fold 7 (HOLDOUT)" if i == 7 else f"fold {i}"
        print(f"  {tag:<16s} train {len(tr):6d} test {len(te):5d} | rank IC {ic:+.4f} | "
              f"book day {bd.mean() * 100:+.3f} % SR/day {bd.mean() / bd.std():+.3f}", flush=True)
        if i < 7:
            preds.append((p, te))
            days.append(bd)
            ics.append(ic)
    s = pd.concat(days)
    sr = s.mean() / s.std()
    pos = sum(x.mean() > 0 for x in days)
    print(f"== folds 0-6: rank IC {np.mean(ics):+.4f} | book day {s.mean() * 100:+.3f} % SR/day {sr:+.4f} "
          f"folds>0 {pos}/7 | {len(s)} days | {_time.time() - t0:.0f} s")
    if a.profile:
        pp, dd = np.concatenate([x for x, _ in preds]), pd.concat([y for _, y in preds])
        print("   profile: " + profile(pp, dd, a.h, a.k))
    row = {"when": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M"), "model": a.model, "target": a.target,
           "h": a.h, "feats": a.feats, "loss": kw.get("loss", a.loss if a.model == "mlp" else ""), "k": a.k,
           "halflife": a.halflife, "params": " ".join(a.param), "ic": round(np.mean(ics), 5),
           "day_pct": round(s.mean() * 100, 4), "sr_day": round(sr, 4), "folds_pos": pos, "holdout": a.holdout,
           "note": a.note}
    new = not os.path.exists(TRIALS)
    with open(TRIALS, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


if __name__ == "__main__":
    main()
