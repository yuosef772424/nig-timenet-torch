"""Round P0-3c (PREREGISTERED.md, "Round P0-3c"): E5 maker's market beta and a causal beta hedge.
Usage: beta_hedge.py [--proxy btceth] LOGS_DIR OUT_DIR TAG [TAG ...]
  --proxy btceth (round P0-3d): the market is the mean of BTCUSDT's and ETHUSDT's 4 h returns, not all coins'.
  LOGS_DIR  read_night's logs (TAG_days.parquet, TAG_netted.txt); OUT_DIR a run's out folder (its TEST panels give
  the market's day move: the coins' mean 4 h return per bar, summed over the day)."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from account import block_ci, drawdown
from combo import exposures
from dsr import dsr, sharpe

KEY, HEDGE_RT, LOOKBACK, MIN_DAYS = "E5_rel_mark_net_0.0004", 0.0004, 90, 30
V_SD, REF_N = 0.0337, 100


def market(out: str, coins: tuple[str, ...] = ()) -> pd.Series:
    days = []
    for d in sorted(glob.glob(f"{out}/fold_*_seed_*")):
        if not Path(f"{d}/panel_frame_test.parquet").exists():
            continue
        f = pd.read_parquet(f"{d}/panel_frame_test.parquet", columns=["time", "coin", "y_ret"])
        if coins:
            f = f[f["coin"].isin(coins)]
        bar = f.groupby(pd.to_datetime(f["time"]))["y_ret"].mean()
        days.append(bar.groupby(bar.index.floor("D")).sum())
    m = pd.concat(days)
    return m[~m.index.duplicated()].sort_index()


def causal_beta(p: pd.Series, m: pd.Series) -> pd.Series:
    b = np.zeros(len(p))
    pv, mv = p.to_numpy(), m.to_numpy()
    for i in range(len(p)):
        lo = max(0, i - LOOKBACK)
        if i - lo >= MIN_DAYS:
            x, y = mv[lo:i], pv[lo:i]
            vx = x.var()
            b[i] = 0.0 if vx == 0 else float(((x - x.mean()) * (y - y.mean())).mean() / vx)
    return pd.Series(b, index=p.index)


def line(name: str, s: pd.Series, fold: pd.Series) -> None:
    series = [s[fold == f] for f in sorted(fold.unique())]
    lo, hi = block_ci(series)
    dd = drawdown(s.to_numpy())
    cal = s.mean() * 365 / dd if dd > 0 else np.inf
    v = s.to_numpy()
    print(f"  {name:22s} day {s.mean() * 100:+.3f}% [block90 {lo * 100:+.3f}, {hi * 100:+.3f}] folds>0 "
          f"{sum(x.mean() > 0 for x in series)}/{len(series)} | SR/day {sharpe(v):+.4f} maxDD {dd * 100:.1f}% "
          f"Calmar {cal:.2f} | DSR N{REF_N} {dsr(v, V_SD ** 2, REF_N):.3f}", flush=True)


def main(logs: str, out: str, *tags: str, proxy: tuple[str, ...] = ()) -> None:
    mkt = market(out, proxy)
    if proxy:
        ew = market(out)
        top = ew >= ew.quantile(0.95)
        print(f"== proxy {proxy}: day corr with the equal-weight basket {mkt.corr(ew.reindex(mkt.index)):+.3f}")
    for tag in tags:
        d = pd.read_parquet(Path(logs) / f"{tag}_days.parquet")
        g = d[d["key"] == KEY]
        ex = exposures(Path(logs) / f"{tag}_netted.txt")["E5_rel"]
        per = g.groupby(["day", "fold"])["pnl"].sum().reset_index()
        per["day"] = pd.to_datetime(per["day"])
        per = per.drop_duplicates("day").set_index("day").sort_index()
        p, fold = per["pnl"] / ex, per["fold"]
        m = mkt.reindex(p.index).fillna(0.0)
        x = np.column_stack([np.ones(len(m)), m.to_numpy()])
        coef, res, *_ = np.linalg.lstsq(x, p.to_numpy(), rcond=None)
        resid = p.to_numpy() - x @ coef
        se = np.sqrt(np.diag(np.linalg.inv(x.T @ x)) * resid.var(ddof=2))
        b = causal_beta(p, m)
        hedged = p - b * m - b.diff().abs().fillna(0.0) * HEDGE_RT
        top = (ew >= ew.quantile(0.95)).reindex(p.index).fillna(False) if proxy else m >= m.quantile(0.95)
        print(f"== {tag}: {len(p)} days | full-sample a {coef[0] * 100:+.3f}%/day (t {coef[0] / se[0]:+.2f}) "
              f"b {coef[1]:+.3f} (t {coef[1] / se[1]:+.2f}) | causal b mean {b.mean():+.3f} sd {b.std():.3f} | "
              f"corr raw / mkt {p.corr(m):+.2f} hedged / mkt {hedged.corr(m):+.2f}")
        line("raw", p, fold)
        line("hedged (causal b)", hedged, fold)
        print(f"  market top-5% days ({int(top.sum())}): raw {p[top].mean() * 100:+.2f}% hedged "
              f"{hedged[top].mean() * 100:+.2f}% per day")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:2] == ["--proxy", "btceth"]:
        main(*args[2:], proxy=("BTCUSDT", "ETHUSDT"))
    else:
        main(*args)
