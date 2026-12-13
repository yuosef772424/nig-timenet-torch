"""Round SEAL reading (diagnostic, printed only): the cross-sectional rank IC per month of the trailing 24 h return
(momentum, model-free) and of E5's margin against the timestamp-centred 5-bar move, over folds 0-7 (WD draw panel
frames) and the sealed rows; and on the sealed rows the legs and coins of E5.
Usage: diag_regime.py SEALED_ROWS WD_OUT FOLD7_OUT"""
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds


def ic_by_month(df, col):
    def one(g):
        return g[col].rank().corr(g["rk"].rank()) if g["rk"].notna().sum() > 5 else np.nan
    per_t = df.groupby("time").apply(one)
    return per_t.groupby(per_t.index.to_period("M")).mean()


def panel(outs):
    parts = []
    for out in outs:
        runs, folds = runs_and_folds(out)
        for fold in folds:
            tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
            j = tabs[0].copy()
            key = pd.MultiIndex.from_frame(j[["time", "coin"]])
            j["margin"] = np.mean([t[["time", "coin"]].assign(m=margin(t)).set_index(["time", "coin"])["m"]
                                   .reindex(key).to_numpy() for t in tabs], axis=0)
            j["rk"] = centred(fwd(j, 5), j["time"].to_numpy())
            parts.append(j[["time", "coin", "margin", "ret_1d", "rk"]])
    return pd.concat(parts)


def main(sealed, wd_out, f7_out):
    p = panel([wd_out, f7_out])
    s = pd.read_parquet(sealed)
    s["rk"] = centred(s["fwd"].to_numpy(), s["time"].to_numpy())
    allr = pd.concat([p, s[["time", "coin", "margin", "ret_1d", "rk"]]])
    mom, mar = ic_by_month(allr, "ret_1d"), ic_by_month(allr, "margin")
    print("month    IC(ret_1d)  IC(margin)")
    for k in mom.index:
        print(f"{k}  {mom[k]:+.3f}      {mar[k]:+.3f}")
    for lo, hi, name in (("2023-01", "2026-06", "folds 0-6"), ("2026-06", "2026-10", "fold 7"),
                         ("2026-10", "2027-01", "sealed")):
        sel = (mom.index >= pd.Period(lo)) & (mom.index < pd.Period(hi))
        print(f"{name}: mean monthly IC momentum {mom[sel].mean():+.3f}, margin {mar[sel].mean():+.3f}, "
              f"months with momentum IC < 0: {(mom[sel] < 0).sum()}/{sel.sum()}")
    e = s[s["side"] != 0].copy()
    e["pnl"] = e["side"] * e["rk"]
    print(f"sealed E5 legs (unsized, centred move): long n {int((e.side > 0).sum())} mean "
          f"{e.loc[e.side > 0, 'pnl'].mean() * 100:+.3f}%, short n {int((e.side < 0).sum())} mean "
          f"{e.loc[e.side < 0, 'pnl'].mean() * 100:+.3f}%")
    print(f"sealed: share of E5 trades on the side of the coin's trailing 24 h move (momentum-like): "
          f"{np.mean(np.sign(e['side']) == np.sign(e['ret_1d'] - e.groupby('time')['ret_1d'].transform('mean'))):.3f}")
    by = e.groupby("coin")["pnl"].agg(["count", "sum"]).sort_values("sum")
    print("sealed per coin (unsized sum of centred P&L): worst " +
          ", ".join(f"{c} {v * 100:+.1f}%" for c, v in by["sum"].head(4).items()) + " | best " +
          ", ".join(f"{c} {v * 100:+.1f}%" for c, v in by["sum"].tail(3).items()))
    print(f"sealed: bars with top margin > 0: {np.mean(s.groupby('time')['margin'].max() > 0):.3f}, "
          f"mean cross-sectional margin {s['margin'].mean():+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
