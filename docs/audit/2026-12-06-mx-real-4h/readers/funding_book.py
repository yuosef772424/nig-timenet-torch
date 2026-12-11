"""Round P0-4 (PREREGISTERED.md, "Round P0-4"): the perpetual funding paid and received by the E5 maker book.
Usage: funding_book.py FUND_DIR LOGS_DIR TAG OUT [OUT ...]
  FUND_DIR  fetch_vision.py's files (funding_<COIN>.parquet: calc_time ms, last_funding_rate per settlement).
  LOGS_DIR / TAG  read_night's TAG_days.parquet and TAG_netted.txt of the same OUT folders (the check and the hedge).
The book is netted.py's E5_rel (split, 5-bar hold, held in units, the relative basket leg included). A settlement at
time T is paid by the position held over the bar (T - 4 h, T]: a bar's row t holds over (t, t + 4 h], so a trade that
enters at T does not pay T's settlement and one that exits at T does. Long pays a positive rate, short receives it.
The cost stress: net at a round trip c = gross - turnover * c / 2, so it is read from the maker net and the gross."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from beta_hedge import HEDGE_RT, causal_beta, line, market
from books_r11 import margin
from books_side import sides
from combo import exposures
from edge import fwd
from netted import grid
from read_r5 import load
from runs import runs_and_folds

K, KEY, RT, STRESS = 5, "E5_rel_mark_net_0.0004", 0.0004, (0.0008, 0.0016)


def rates(fund_dir: str, coins, index) -> pd.DataFrame:
    """Per coin, the sum of the funding rates settled in each bar row's (t, t + 4 h]."""
    out = {}
    for c in coins:
        p = Path(fund_dir) / f"funding_{c}.parquet"
        if not p.exists():
            out[c] = pd.Series(0.0, index=index)
            continue
        f = pd.read_parquet(p)
        t = pd.to_datetime(f["calc_time"], unit="ms").dt.round("min")
        row = (t - pd.Timedelta(seconds=1)).dt.floor("4h")
        out[c] = f["last_funding_rate"].groupby(row.to_numpy()).sum().reindex(index).fillna(0.0)
    return pd.DataFrame(out, index=index)


def fold_book(j, fund_dir):
    """Day series of one fold: gross P&L (the check against netted.py), funding of the long, short and basket legs,
    and the basket's mean rate."""
    ts = j["time"].to_numpy()
    m, s = j["m"].to_numpy(), j["s"].to_numpy()
    side = sides(m, ts, "split")
    fk = fwd(j, K)
    w = np.clip(s.mean() / s, 0.2, 5.0)
    ok = (side != 0) & np.isfinite(fk)
    a = grid(j, np.where(ok, side * w * 5 / K, 0.0))
    r = grid(j, j["y_ret"].to_numpy(), np.nan).reindex(columns=a.columns).fillna(0.0)
    p = (1 + r).cumprod().shift(1).fillna(1.0)
    v = grid(j, np.isfinite(fk).astype(float)).reindex(columns=a.columns).fillna(0.0)
    basket = v.div(v.sum(axis=1).replace(0, np.nan), axis=0).mul(a.sum(axis=1), axis=0).fillna(0.0) / p
    coin = (a / p).rolling(K, min_periods=1).sum() * p                # signed value of the coin legs held
    hedge = -basket.rolling(K, min_periods=1).sum() * p              # the relative leg (minus the entry basket)
    f = rates(fund_dir, a.columns, a.index)
    live = v.rolling(K, min_periods=1).max() > 0
    fm = (f.where(v > 0).mean(axis=1)).fillna(0.0)                    # the basket's mean rate per bar row
    day = a.index.floor("D")
    gross = ((coin + hedge) / p * (p.shift(-1) - p)).sum(axis=1)
    lg = -(coin.clip(lower=0) * f).sum(axis=1)
    sh = -(coin.clip(upper=0) * f).sum(axis=1)
    hd = -(hedge * f).sum(axis=1)
    rows = pd.DataFrame({"gross": gross, "long": lg, "short": sh, "basket": hd, "fm": fm}).where(live.any(axis=1), 0.0)
    return rows.groupby(day).sum()


def main(fund_dir: str, logs: str, tag: str, *outs: str) -> None:
    runs, folds = runs_and_folds(*outs)
    key = ["time", "coin"]
    parts = []
    for fold in folds:
        tabs = [load(f"{o}/{fold}_seed_{s}") for o, s in runs]
        j = tabs[0].copy()
        idx = pd.MultiIndex.from_frame(j[key])
        j["m"] = np.mean([t[key].assign(m=margin(t)).set_index(key)["m"].reindex(idx).to_numpy() for t in tabs], 0)
        j["s"] = np.exp(np.mean([t.set_index(key)["y_close_difficulty"].reindex(idx).to_numpy() for t in tabs], 0))
        d = fold_book(j, fund_dir)
        parts.append(d)
        print(f"== {fold}: days {len(d)}", flush=True)
    fd = pd.concat(parts)
    fd = fd[~fd.index.duplicated()].sort_index()
    ex = exposures(Path(logs) / f"{tag}_netted.txt")["E5_rel"]
    g = pd.read_parquet(Path(logs) / f"{tag}_days.parquet")
    g = g[g["key"] == KEY].groupby(["day", "fold"])["pnl"].sum().reset_index()
    g["day"] = pd.to_datetime(g["day"])
    g = g.drop_duplicates("day").set_index("day").sort_index()
    p, fold = g["pnl"] / ex, g["fold"]
    chk = pd.read_parquet(Path(logs) / f"{tag}_days.parquet")
    chk = chk[chk["key"] == "E5_rel_mark_gross"].groupby(["day", "fold"])["pnl"].sum().reset_index()
    chk = chk.drop_duplicates("day").set_index(pd.to_datetime(chk.drop_duplicates("day")["day"]))["pnl"]
    cost = (chk.reindex(p.index).fillna(0.0) / ex - p) / RT            # the netted turnover per capital, in RT units
    gap = (fd["gross"].reindex(chk.index) - chk).abs()
    print(f"  check: gross here vs netted.py E5_rel_mark_gross, max day gap {gap.max():.2e} "
          f"(mean |day| {chk.abs().mean():.2e})")
    legs = fd[["long", "short", "basket"]].reindex(p.index).fillna(0.0) / ex
    fund = legs.sum(axis=1)
    fm = fd["fm"].reindex(p.index).fillna(0.0)
    print(f"== {tag}: {len(p)} days, exposure {ex:.2f} units; funding per capital and day (sum over the day's "
          f"settlements): long leg {legs['long'].mean() * 100:+.4f}% short leg {legs['short'].mean() * 100:+.4f}% "
          f"basket leg {legs['basket'].mean() * 100:+.4f}% total {fund.mean() * 100:+.4f}% | basket mean rate "
          f"{fm.mean() * 100:+.4f}% a day")
    print(f"  funding / net P&L {fund.sum() / p.sum():+.3f} | days with |funding| > 0.05% "
          f"{(fund.abs() > 5e-4).mean():.3f}")
    for y, x in fund.groupby(fund.index.year):
        print(f"  year {y}: funding {x.mean() * 100:+.4f}% a day, net {p[x.index].mean() * 100:+.3f}% a day")
    pf = p + fund
    mkt = market(outs[0]).reindex(p.index).fillna(0.0)
    b = causal_beta(pf, mkt)
    hedged = pf - b * mkt - b.diff().abs().fillna(0.0) * HEDGE_RT + b * fm
    b0 = causal_beta(p, mkt)
    line("raw (no funding)", p, fold)
    line("raw + funding", pf, fold)
    line("hedged (no funding)", p - b0 * mkt - b0.diff().abs().fillna(0.0) * HEDGE_RT, fold)
    line("hedged + funding", hedged, fold)
    for rt in STRESS:   # a round-trip cost above maker's: adverse selection on the fills (Albers et al. 2025)
        q = pf - cost * (rt - RT)
        bq = causal_beta(q, mkt)
        line(f"hedged + funding RT {rt}", q - bq * mkt - bq.diff().abs().fillna(0.0) * HEDGE_RT + bq * fm, fold)
    print(f"  hedge leg funding {(b * fm).mean() * 100:+.4f}% a day (causal b mean {b.mean():+.3f})")


if __name__ == "__main__":
    main(*sys.argv[1:])
