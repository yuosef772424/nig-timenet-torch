"""Round ALPHAATTR (PREREGISTERED.md): which coins and trades carried E5's alpha, and which broke. Book only.
A trade is an E5 leg (side != 0); unsized P&L = side x timestamp-centred 5-bar move - 0.0004. Periods: GOOD (WD folds
0-6), FOLD7, SEALED. Where a day is in two sources the later source wins (as factattr's assemble).
Usage: alphaattr.py WD_OUT FOLD7_OUT SEALED_ROWS"""
import sys

import numpy as np
import pandas as pd
from books_r11 import margin
from books_side import sides
from edge import fwd
from forest_merges import centred
from read_r5 import load
from runs import runs_and_folds

KEY = ["time", "coin"]
K, MAKER = 5, 0.0004
PERIODS = ["GOOD", "FOLD7", "SEALED"]
TOP_N, SHARE_MIN = 5, 0.60


def mom_decile(r1, ts):
    """Decile 0..9 of r1 inside each timestamp (rank / count; centring does not change ranks)."""
    pct = pd.Series(np.asarray(r1, float)).groupby(np.asarray(ts)).rank(pct=True).to_numpy()
    return np.clip(np.ceil(pct * 10).astype(int) - 1, 0, 9)


def tercile_edges(size_good):
    return np.quantile(np.asarray(size_good, float), [1 / 3, 2 / 3])


def tercile(size, edges):
    return np.searchsorted(edges, np.asarray(size, float), side="right")


def top_share(coin_sum_good, coin_sum_fresh, n=TOP_N):
    """Top n coins by GOOD sum: (names, share of GOOD total, share of the FOLD7+SEALED total)."""
    top = list(coin_sum_good.sort_values(ascending=False).index[:n])
    g = float(coin_sum_good[top].sum() / coin_sum_good.sum())
    tot = float(coin_sum_fresh.sum())
    f = float(coin_sum_fresh.reindex(top).fillna(0.0).sum() / tot) if tot != 0 else np.nan
    return top, g, f, tot


def verdict(share_good, share_loss, fresh_total, need=SHARE_MIN):
    """CONCENTRATED iff both shares >= need; the loss part applies only if fresh_total < 0."""
    if fresh_total >= 0:
        return "DIFFUSE", "loss rule not applicable (FOLD7+SEALED total is not negative)"
    ok = share_good >= need and share_loss >= need
    return ("CONCENTRATED" if ok else "DIFFUSE"), ""


def trades_from(j, label, m, s, rk, side=None):
    """All rows of a source, with trade columns; ``side`` given for the sealed rows, else E5 split."""
    ts = j["time"].to_numpy()
    r1 = j["ret_1d"].to_numpy(float)
    r1c = r1 - pd.Series(r1).groupby(ts).transform("mean").to_numpy()
    sd = sides(np.asarray(m, float), ts, "split") if side is None else np.asarray(side, float)
    d = pd.DataFrame({"time": j["time"].to_numpy(), "coin": j["coin"].to_numpy(), "side": sd, "size": s,
                      "pnl": sd * np.asarray(rk, float) - MAKER, "dec": mom_decile(r1, ts),
                      "momside": np.sign(sd) == np.sign(r1c), "label": label})
    d["day"] = pd.DatetimeIndex(d["time"]).floor("D")
    return d[(d["side"] != 0) & np.isfinite(d["pnl"])]


def source_wd(out):
    runs, folds = runs_and_folds(out)
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{x}") for o, x in runs]
        j = tabs[0]
        idx = pd.MultiIndex.from_frame(j[KEY])
        m = np.mean([t[KEY].assign(m=margin(t)).set_index(KEY)["m"].reindex(idx).to_numpy() for t in tabs], axis=0)
        s = np.exp(np.mean([t.set_index(KEY)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], axis=0))
        rk = centred(fwd(j, K), j["time"].to_numpy())
        yield fold, trades_from(j, fold, m, s, rk)


def source_sealed(path):
    j = pd.read_parquet(path)
    j["time"] = pd.to_datetime(j["time"])
    rk = centred(j["fwd"].to_numpy(float), j["time"].to_numpy())
    return trades_from(j, "sealed", j["margin"].to_numpy(float), np.exp(j["difficulty"].to_numpy(float)), rk,
                       side=j["side"].to_numpy(float))


def assemble(sources):
    """Later source wins on a shared day: drop the earlier source's trades on days a later source has."""
    kept, seen = [], set()
    for lab, d in reversed(sources):
        days = set(d["day"])
        lost = sorted(days & seen)
        if lost:
            print(f"  overlap: {lab} loses {len(lost)} days {[x.date().isoformat() for x in lost]}")
        kept.append(d[~d["day"].isin(seen)])
        seen |= days
    out = pd.concat(kept[::-1]).reset_index(drop=True)
    print(f"  overlap days dropped in all: {sum(len(set(d['day'])) for _, d in sources) - out['day'].nunique()}",
          flush=True)
    return out


def period_of(label):
    return {"fold_007": "FOLD7", "sealed": "SEALED"}.get(label, "GOOD")


def cell(g):
    return f"n {len(g):6d} mean {g['pnl'].mean() * 100:+8.4f}% sum {g['pnl'].sum() * 100:+9.3f}%" if len(g) else \
        "n      0 mean        - sum         -"


def mean_cols(d, by):
    t = d.groupby([by, "period"])["pnl"].agg(["count", "mean"]).unstack("period")
    for k in t.index:
        print("  " + f"{str(k):<8s}" + " | ".join(
            f"{p} n {int(t.loc[k, ('count', p)]) if not np.isnan(t.loc[k, ('count', p)]) else 0:6d} mean "
            f"{t.loc[k, ('mean', p)] * 100:+8.4f}%" if ("mean", p) in t.columns else f"{p} n 0" for p in PERIODS))


def main(wd_out, f7_out, sealed):
    print(f"sealed rows: {sealed}")
    src = list(source_wd(wd_out)) + list(source_wd(f7_out)) + [("sealed", source_sealed(sealed))]
    d = assemble(src)
    d["period"] = d["label"].map(period_of)
    d["leg"] = np.where(d["side"] > 0, "long", "short")
    print(f"== trades: {d.groupby('period').size().reindex(PERIODS).to_dict()}; GOOD folds "
          f"{sorted(d.loc[d.period == 'GOOD', 'label'].unique())}")
    print("== per coin and leg (unsized P&L = side x rk - 0.0004; sums are sums of per-trade fractions)")
    for coin in sorted(d["coin"].unique()):
        for leg in ("long", "short", "both"):
            g = d[d["coin"] == coin] if leg == "both" else d[(d["coin"] == coin) & (d["leg"] == leg)]
            print(f"  {str(coin):<10s} {leg:<5s} " + " | ".join(f"{p} {cell(g[g.period == p])}" for p in PERIODS))
    print(f"== top {TOP_N} coins by GOOD sum")
    cs = d.groupby(["period", "coin"])["pnl"].sum().unstack("period").fillna(0.0)
    fresh = cs.get("FOLD7", 0.0) + cs.get("SEALED", 0.0)
    top, sg, sl, tot = top_share(cs["GOOD"], fresh)
    print(f"  top {TOP_N}: {top}")
    print(f"  share of GOOD summed P&L: {sg * 100:.1f}% (GOOD total {cs['GOOD'].sum() * 100:+.3f}%)")
    print(f"  FOLD7+SEALED total {tot * 100:+.3f}%; top-5 sum {fresh.reindex(top).fillna(0).sum() * 100:+.3f}%; "
          f"share of it: {sl * 100:.1f}%")
    v, note = verdict(sg, sl, tot)
    print(f"  VERDICT: {v} {note}".rstrip())
    print("== momentum deciles of ret_1d inside the timestamp (0 = lowest), per leg (printed, counted for nothing)")
    for leg in ("long", "short", "both"):
        print(f" leg {leg}")
        mean_cols(d if leg == "both" else d[d["leg"] == leg], "dec")
    print("  share of trades on the momentum side (side == sign of centred ret_1d): " +
          ", ".join(f"{p} {d.loc[d.period == p, 'momside'].mean() * 100:.1f}%" for p in PERIODS))
    print("== size terciles (exp(difficulty); cuts fitted on GOOD trades; 0 = smallest)")
    edges = tercile_edges(d.loc[d.period == "GOOD", "size"])
    print(f"  cuts {edges}")
    d["terc"] = tercile(d["size"], edges)
    mean_cols(d, "terc")
    print("== hour of the decision close (UTC)")
    d["hour"] = pd.DatetimeIndex(d["time"]).hour
    mean_cols(d, "hour")
    print("== legs: mean P&L per period; share of GOOD summed P&L")
    gs = d.loc[d.period == "GOOD", "pnl"].sum()
    for leg in ("long", "short"):
        g = d[d["leg"] == leg]
        print(f"  {leg:<5s} " + " | ".join(f"{p} n {int((g.period == p).sum()):6d} mean "
              f"{g.loc[g.period == p, 'pnl'].mean() * 100:+8.4f}%" for p in PERIODS) +
              f" | share of GOOD sum {g.loc[g.period == 'GOOD', 'pnl'].sum() / gs * 100:.1f}%")


if __name__ == "__main__":
    main(*sys.argv[1:4])
