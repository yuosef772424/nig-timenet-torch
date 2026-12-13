"""Round CS (PREREGISTERED.md, "Round CS"): confidence, sigma, epistemic and aleatoric of the close head as causal
filters on the E5 split book (hold 5, maker), ensemble and each seed; Calmar / max drawdown; the C7 error map.
No training. Usage: cs_heads.py OUT [OUT ...]   (every seed found in the folders, as ens_filters.py)"""
import sys

import numpy as np
import pandas as pd
from account import block_ci, drawdown
from books_r11 import RT, margin
from books_side import day_pnl, sides
from edge import fwd
from ens_books import line
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

from nig_timenet_torch.stats import metrics

KEY = ["time", "coin"]
# name: (column, keep high?)
MEASURES = {"confidence": ("y_close_confidence", True), "sigma": ("sigma", False),
            "epistemic": ("y_close_epistemic", False), "aleatoric": ("y_close_aleatoric", False)}
HEADS = {"y_close_confidence": "confidence", "y_close_epistemic": "epistemic", "y_close_aleatoric": "aleatoric"}


def fold_frame(d):
    """`load` (panel frame + decision logits + difficulty) with the table's confidence / epistemic / aleatoric."""
    j = load(d)
    t = pd.read_parquet(f"{d}/test_table.parquet", columns=["prediction_made_at", "asset", *HEADS])
    t = t.rename(columns={"prediction_made_at": "time", "asset": "coin"})
    t["time"] = pd.to_datetime(t["time"]).dt.tz_localize(None)
    return j.merge(t, on=KEY, validate="1:1")


def thresholds(v, mask, times, days=30, need=20):
    """Per row: the median of v over the mask rows of the trailing `days` days at EARLIER timestamps (NaN when fewer
    than `need` earlier trades): the causal rule of `ens_filters.conviction` with v in place of |margin|."""
    d = pd.DataFrame({"t": times[mask], "a": v[mask]}).sort_values("t")
    thr_t, hist = {}, []
    for t, vals in d.groupby("t")["a"].apply(list).items():
        lo = t - pd.Timedelta(days=days)
        hist = [(ht, a) for ht, a in hist if ht >= lo]
        thr_t[t] = np.nanmedian([a for _, a in hist]) if len(hist) >= need else np.nan
        hist.extend((t, a) for a in vals)
    return pd.Series(times).map(thr_t).to_numpy(dtype=float)


def keep_book(side, v, times, high):
    """(kept, opposite) books: keep the trades whose v is above (high) / below its trailing median; the opposite keeps
    the other side. Rows without a threshold or with a NaN v are in neither."""
    thr = thresholds(v, side != 0, times)
    up, down = v > thr, v < thr
    k, o = (up, down) if high else (down, up)
    return np.where(k, side, 0.0), np.where(o, side, 0.0)


def measure_books(u, side, times):
    out = {}
    for name, (col, high) in MEASURES.items():
        out[f"F_{name}"], out[f"O_{name}"] = keep_book(side, u[col].to_numpy(float), times, high)
    return out


def units(frames, aligned):
    """The ensemble (seed means; the size from the mean log difficulty, as ens_filters) and each seed's own frame."""
    cols = ["m", "mu", "sigma", "pred_high", "pred_low", "y_close_difficulty", *HEADS]
    ens = pd.DataFrame({c: np.mean([p[c].to_numpy(float) for p in aligned], axis=0) for c in cols})
    out = [("ens", ens)] + [(f"seed{k}", p) for k, p in frames]
    for _, u in out:
        u["s"] = np.exp(u["y_close_difficulty"].to_numpy())
    return out


def fold_units(outs):
    """Yields (fold, j, units) per fold: every unit's rows are in the first seed's row order."""
    runs, folds = runs_and_folds(*outs)
    for fold in folds:
        tabs = [fold_frame(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        aligned = []
        for t in tabs:
            a = t.assign(m=margin(t)).set_index(KEY).reindex(idx).reset_index()
            aligned.append(a)
        yield fold, j, units([(s, a) for (_, s), a in zip(runs, aligned, strict=True)], aligned)


def unit_books(u, j, extra):
    ts = j["time"].to_numpy()
    side = sides(u["m"].to_numpy(), ts, "split")
    books = {"E5": side}
    for f in extra:
        books.update(f(u, side, ts))
    return books


def report(name, per_fold):
    v = line(name, per_fold)
    dd = drawdown(v.to_numpy())
    cal = v.mean() * 365 / dd if dd > 0 else np.inf
    print(f"  {'':16s} Calmar {cal:.2f} maxDD {dd * 100:.2f}% (cumulative daily sum) SR/day {v.mean() / v.std():.4f}",
          flush=True)


def terciles(j, side, u, rk, fold):
    """C7 error map: E5 trades of the fold by tercile of each ensemble measure."""
    w = np.clip(u["s"].mean() / u["s"].to_numpy(), 0.2, 5.0)
    sel = (side != 0) & np.isfinite(rk)
    days = j["time"].dt.floor("D").to_numpy()
    for name, (col, _) in MEASURES.items():
        v = pd.Series(u[col].to_numpy()[sel]).rank(method="first")
        tier = pd.qcut(v, 3, labels=False).to_numpy() if sel.sum() >= 3 else np.zeros(sel.sum(), int)
        pnl = (w * (side * rk - RT))[sel]
        for q in range(3):
            p, dd = pnl[tier == q], days[sel][tier == q]
            if not len(p):
                continue
            win, loss = p[p > 0], p[p <= 0]
            dser = pd.Series(p).groupby(dd).sum()
            lo, hi = block_ci([dser.reset_index(drop=True)])
            print(f"   {fold} {name:10s} T{q + 1} trades {len(p):4d} days {len(dser):3d} hit {np.mean(p > 0):.3f} "
                  f"net/trade {p.mean() * 100:+.3f}% w/l "
                  f"{(win.mean() / -loss.mean()) if len(win) and len(loss) else np.nan:.2f} "
                  f"day-mean block90 [{lo * 100:+.3f}, {hi * 100:+.3f}]%")


def decile_ic(j, u, rk, fold):
    ts = j["time"].to_numpy()
    mu = u["mu"].to_numpy()
    for name in ("confidence", "sigma"):
        col = MEASURES[name][0]
        dec = pd.qcut(pd.Series(u[col].to_numpy()).rank(method="first"), 10, labels=False).to_numpy()
        ics = []
        for q in range(10):
            ok = (dec == q) & np.isfinite(rk) & np.isfinite(mu)
            ics.append(metrics.rank_ic(rk[ok], mu[ok], ts[ok]) if ok.sum() > 2 else np.nan)
        print(f"   {fold} IC of mu by decile of {name} (D1 low .. D10 high): " + " ".join(f"{x:+.3f}" for x in ics))


def main(*outs, extra=(measure_books,), error_map=True):
    day, kept = {}, {}
    for fold, j, us in fold_units(outs):
        ts = j["time"].to_numpy()
        rk = centred(fwd(j, 5), ts)
        for uname, u in us:
            books = unit_books(u, j, extra)
            n = int((books["E5"] != 0).sum())
            for b, sd in books.items():
                day.setdefault((uname, b), []).append(day_pnl(j, sd, u["s"].to_numpy(), rk, RT))
                kept.setdefault((uname, b), []).append((int((sd != 0).sum()), n))
            if uname == "ens" and error_map:
                terciles(j, books["E5"], u, rk, fold)
                decile_ic(j, u, rk, fold)
        print(f"== {fold} done: E5 trades {kept[('ens', 'E5')][-1][0]}", flush=True)
    for uname in dict.fromkeys(k[0] for k in day):
        print(f"== pooled {uname} (E5 = split book hold 5 maker; F_m = kept side of the trailing 30-day median of m; "
              "O_m = the opposite side)")
        for (un, b), per_fold in day.items():
            if un == uname:
                report(b, per_fold)
                k = kept[(un, b)]
                print(f"  {'':16s} share of E5 trades kept {sum(a for a, _ in k) / max(sum(c for _, c in k), 1):.3f} "
                      "per fold " + " ".join(f"{a / max(c, 1):.2f}" for a, c in k))


if __name__ == "__main__":
    main(*sys.argv[1:])
