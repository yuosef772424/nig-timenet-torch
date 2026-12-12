"""Rounds FACTATTR and EDGEDECAY (PREREGISTERED.md): what the shared edge is, and how it left.
Day series (per capital, day_capital, 5-bar hold, timestamp-centred move) of E5 (margin, size exp(difficulty), maker
0.0004), MOM (timestamp-centred ret_1d, size 1, cost 0) and ACT (timestamp-centred |ret_1d|, size 1, cost 0) over folds
0-6 of the WD draw, fold 7, and the sealed rows. Where sources share a day the later source wins (overlaps printed).
Newey-West: Bartlett weights, 5 lags, no small-sample correction (statsmodels cov_type="HAC", maxlags=5).
Usage: factattr.py WD_OUT FOLD7_OUT SEALED_ROWS"""
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import sides
from e5_long import day_capital
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

KEY = ["time", "coin"]
K, LAGS, MAKER = 5, 5, 0.0004
FACTORS = ["MOM", "ACT"]


def ols_nw(y, x, lags=LAGS):
    """OLS of y on [1, x]: betas (const first), Newey-West t, R2."""
    x = np.column_stack([np.ones(len(y)), x])
    xtx_i = np.linalg.inv(x.T @ x)
    b = xtx_i @ x.T @ y
    u = y - x @ b
    xu = x * u[:, None]
    s = xu.T @ xu
    for lag in range(1, lags + 1):
        g = xu[lag:].T @ xu[:-lag]
        s += (1 - lag / (lags + 1)) * (g + g.T)
    se = np.sqrt(np.diag(xtx_i @ s @ xtx_i))
    r2 = 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))
    return b, b / se, float(r2)


def decompose(y, x, b):
    """E mean, alpha, per-factor beta x factor mean (with the betas ``b``, const first)."""
    parts = b[1:] * x.mean(0)
    return {"mean": float(y.mean()), "alpha": float(y.mean() - parts.sum()), "parts": parts}


def roll_share(x, length, fresh):
    """Mean-of-window distribution of every ``length`` consecutive values of x: 5th percentile, share <= fresh."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    w = (c[length:] - c[:-length]) / length
    return float(np.percentile(w, 5)), float(np.mean(w <= fresh)), len(w)


def trend(day_index, y):
    t = np.asarray((pd.DatetimeIndex(day_index) - pd.Timestamp(day_index.iloc[0])).days / 365.25, float)
    b, tt, _ = ols_nw(np.asarray(y, float), t[:, None])
    return float(b[1]), float(tt[1])


def books_of(j, m, s):
    ts = j["time"].to_numpy()
    rk = centred(fwd(j, K), ts)
    return books_from(j, ts, rk, m, s, j["ret_1d"].to_numpy(float))


def books_from(j, ts, rk, m, s, r1):
    r1c = r1 - pd.Series(r1).groupby(ts).transform("mean").to_numpy()
    ar = np.abs(r1)
    arc = ar - pd.Series(ar).groupby(ts).transform("mean").to_numpy()
    one = np.ones(len(j))
    spec = {"E5": (sides(m, ts, "split"), s, MAKER), "MOM": (sides(r1c, ts, "split"), one, 0.0),
            "ACT": (sides(arc, ts, "split"), one, 0.0)}
    return {b: day_capital(j, sd, size, rk, c)[0].sort_index() for b, (sd, size, c) in spec.items()}


def source_wd(out):
    runs, folds = runs_and_folds(out)
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(KEY)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        yield fold, books_of(j, m, s)


def source_sealed(path):
    j = pd.read_parquet(path)
    j["time"] = pd.to_datetime(j["time"])
    ts = j["time"].to_numpy()
    rk = centred(j["fwd"].to_numpy(float), ts)
    return books_from(j, ts, rk, j["margin"].to_numpy(float), np.exp(j["difficulty"].to_numpy(float)),
                      j["ret_1d"].to_numpy(float))


def assemble(sources):
    """sources: [(label, {book: day Series})] in time order; later wins on a shared day. Returns frame + label."""
    rows = pd.concat([pd.DataFrame(b).assign(label=lab) for lab, b in sources]).reset_index(names="day")
    lost = rows[rows.duplicated("day", keep="last")]
    for lab, g in lost.groupby("label"):
        print(f"  overlap: {lab} loses {len(g)} days {[d.date().isoformat() for d in g['day']]}")
    print(f"  overlap days dropped in all: {len(lost)}", flush=True)
    kept = rows.drop_duplicates("day", keep="last").sort_values("day").reset_index(drop=True)
    return kept


def period(d, name, verdict=False):
    x, y = d[FACTORS].to_numpy(), d["E5"].to_numpy()
    b, t, r2 = ols_nw(y, x)
    dec = decompose(y, x, b)
    share = dec["alpha"] / dec["mean"] if dec["mean"] else np.nan
    print(f"  {name:<9s} days {len(d):4d} | alpha {b[0] * 100:+.4f}% (t {t[0]:+.2f}) "
          f"beta MOM {b[1]:+.3f} (t {t[1]:+.2f}) "
          f"ACT {b[2]:+.3f} (t {t[2]:+.2f}) | R2 {r2:.3f} | E5 mean {dec['mean'] * 100:+.4f}% = alpha "
          f"{dec['alpha'] * 100:+.4f}% ({share * 100:+.0f}% of E5) + MOM {dec['parts'][0] * 100:+.4f}% + ACT "
          f"{dec['parts'][1] * 100:+.4f}%", flush=True)
    return b, t, share


def verdict_fa(share, t):
    return "OWN EDGE" if share >= 0.5 and t >= 2 else ("FACTOR" if share < 0.5 or t < 1 else "MIXED")


def verdict_ed(tr_t, fresh, p5):
    return "FADE" if tr_t <= -2 else ("BREAK" if fresh <= p5 else "NEITHER")


def main(wd_out, f7_out, sealed):
    print(f"sealed rows: {sealed}")
    src = [(f, b) for f, b in source_wd(wd_out)] + [(f, b) for f, b in source_wd(f7_out)] + \
          [("sealed", source_sealed(sealed))]
    d = assemble(src)
    d["grp"] = np.where(d["label"].isin([f"fold_00{i}" for i in range(7)]), "f06", d["label"])
    print(f"== series: {len(d)} days {d['day'].min().date()} .. {d['day'].max().date()}; per source: "
          f"{d.groupby('label').size().to_dict()}")
    print("== FACTATTR: E5 day P&L on [1, MOM, ACT] (Newey-West 5 lags)")
    pool = d[d["grp"] == "f06"]
    b6, t6, share6 = period(pool, "folds 0-6")
    for f in sorted(pool["label"].unique()):
        period(pool[pool["label"] == f], f.replace("fold_00", "fold "))
    for lab in ("fold_007", "sealed"):
        period(d[d["label"] == lab], lab.replace("fold_007", "fold 7"))
    print(f"  verdict (folds 0-6 pooled): alpha share {share6 * 100:+.0f}%, alpha t {t6[0]:+.2f} -> "
          f"{verdict_fa(share6, t6[0])}")
    print("  folds 0-6 betas held fixed (alpha not carried): E5 mean, beta.factor mean, share explained")
    fresh = d[d["label"].isin(["fold_007", "sealed"])]
    for name, g in (("fold 7", d[d["label"] == "fold_007"]), ("sealed", d[d["label"] == "sealed"]),
                    ("f7+sealed", fresh)):
        y, x = g["E5"].to_numpy(), g[FACTORS].to_numpy()
        bf = float((b6[1:] * x.mean(0)).sum())
        print(f"   {name:<9s} days {len(g):4d} E5 mean {y.mean() * 100:+.4f}% beta.factor {bf * 100:+.4f}% "
              f"share {bf / y.mean() * 100:+.0f}% (MOM {b6[1] * x[:, 0].mean() * 100:+.4f}%, "
              f"ACT {b6[2] * x[:, 1].mean() * 100:+.4f}%)", flush=True)
    print("== EDGEDECAY")
    n_f = len(fresh)
    for book in ("E5", "MOM"):
        sl, tt = trend(pool["day"], pool[book])
        fm = float(fresh[book].mean())
        p5, share, nw = roll_share(pool[book].to_numpy(), n_f, fm)
        print(f"  {book}: folds 0-6 trend {sl * 100:+.4f}% / day per year (NW t {tt:+.2f}); "
              f"fresh mean {fm * 100:+.4f}% "
              f"over L = {n_f} days; {nw} windows of L in the folds 0-6 day order: 5th pct {p5 * 100:+.4f}%, share of "
              f"windows <= fresh {share:.3f} -> {verdict_ed(tt, fm, p5)}", flush=True)
    print("== rolling 90-day SR / day (last 90 series days at each month's last day; E5, MOM, REV = -MOM)")
    s = d.set_index("day")
    r = pd.DataFrame({k: s[v].rolling(90).mean() / s[v].rolling(90).std() for k, v in
                      (("E5", "E5"), ("MOM", "MOM"))})
    r["REV"] = -r["MOM"]
    last = s.groupby(s.index.to_period("M")).apply(lambda g: g.index.max())
    for day in last:
        v = r.loc[day]
        if v.notna().all():
            print(f"  {day.date()} {s.loc[day, 'label']:<8s} E5 {v['E5']:+.3f}  MOM {v['MOM']:+.3f}  "
                  f"REV {v['REV']:+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
