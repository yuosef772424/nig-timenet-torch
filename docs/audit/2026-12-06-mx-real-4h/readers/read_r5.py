"""Round 5 reading (pre-registered, PREREGISTERED.md round 5): maker round trip 0.0004, 5-bar hold.
Usage: read_r5.py OUT_DIR_OF_ARM [OUT_DIR_OF_ARM ...]   (reads fold_000_seed_{0,1} under each)."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # the readers of this folder
from edge import fwd  # noqa: E402

from nig_timenet_torch.stats import metrics  # noqa: E402

RT, K, Q = 0.0004, 5, 0.10
rng = np.random.default_rng(0)


def load(d):
    f = pd.read_parquet(f"{d}/panel_frame_test.parquet").reset_index(drop=True)
    t = pd.read_parquet(f"{d}/test_table.parquet").drop(columns="timestamp").rename(
        columns={"prediction_made_at": "time", "asset": "coin"})
    t["time"] = pd.to_datetime(t["time"]).dt.tz_localize(None)
    f["time"] = pd.to_datetime(f["time"])
    keep = ["time", "coin", "y_close_difficulty", *[c for c in t.columns if "decision_logits" in c]]
    return f.merge(t[keep], on=["time", "coin"], validate="1:1")


def stats(pnl, days):
    ok = np.isfinite(pnl)
    p, dd = pnl[ok], days[ok]
    if not len(p):
        return "no trades"
    w, lo = p[p > 0], p[p <= 0]
    by_day = pd.Series(p).groupby(dd).sum()
    best5 = by_day.nlargest(5).sum() / by_day.sum() if by_day.sum() != 0 else np.nan
    return (f"n {len(p):5d} net {p.mean() * 100:+.3f}% hit {np.mean(p > 0):.3f} w/l "
            f"{(w.mean() / -lo.mean()) if len(w) and len(lo) else np.nan:.2f} | days {len(by_day)} win "
            f"{np.mean(by_day > 0):.2f} best5 {best5:+.2f}")


def neutral_book(score, rel, wgt, ts, days):
    """Long the top Q, short the bottom Q of each timestamp by score; each position sized w, net of w x RT."""
    s = pd.Series(score)
    rk = s.groupby(ts).rank(pct=True).to_numpy()
    side = np.where(rk > 1 - Q, 1.0, np.where(rk <= Q, -1.0, 0.0))
    sel = side != 0
    return stats((wgt * (side * rel - RT))[sel], days[sel])


def side_book(side, rel, wgt, days):
    sel = side != 0
    return stats((wgt * (side * rel - RT))[sel], days[sel])


for out in (sys.argv[1:] if __name__ == "__main__" else []):
    for seed in (0, 1):
        d = f"{out}/fold_000_seed_{seed}"
        try:
            j = load(d)
        except FileNotFoundError:
            print(out, seed, "not there")
            continue
        r1 = j["y_ret"].to_numpy()
        r5 = fwd(j, K)
        ts = j["time"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        days = j["time"].dt.floor("D").to_numpy()
        tmean = lambda v: pd.Series(v).groupby(ts).transform("mean").to_numpy()   # noqa: E731, B023
        rel5, rel1 = r5 - tmean(r5), r1 - tmean(r1)
        s = np.exp(j["y_close_difficulty"].to_numpy())
        wgt = np.clip(s.mean() / s, 0.2, 5.0)
        mu = j["mu"].to_numpy()
        ok1, ok5 = np.isfinite(r1), np.isfinite(r5)
        print(f"== {out.split('/')[-2]} seed {seed}: rank IC mu vs r1 {metrics.rank_ic(r1[ok1], mu[ok1], ts[ok1]):+.4f}"
              f" | vs rel1 x w {metrics.rank_ic((rel1 * wgt)[ok1], mu[ok1], ts[ok1]):+.4f}"
              f" | vs r5 {metrics.rank_ic(r5[ok5], mu[ok5], ts[ok5]):+.4f}"
              f" | vs rel5 x w {metrics.rank_ic((rel5 * wgt)[ok5], mu[ok5], ts[ok5]):+.4f}"
              f" | mean w {wgt.mean():.2f}, corr(s, sigma) {np.corrcoef(s, j['sigma'])[0, 1]:+.2f}")
        print(" market-neutral top / bottom 10 % per timestamp, risk-sized, 5-bar relative, net 0.0004:")
        scores = {"mu": mu, "mu x w": mu * wgt, "sigma (placebo)": j["sigma"].to_numpy(),
                  "difficulty s (placebo)": s, "asym (placebo)": j["asym"].to_numpy(),
                  "ret_1d momentum (placebo)": j["ret_1d"].to_numpy(),
                  "-ret_1d reversal (placebo)": -j["ret_1d"].to_numpy(), "random (placebo)": rng.random(len(j))}
        for name, sc in scores.items():
            print(f"   {name:28s} {neutral_book(sc, rel5, wgt, ts, days)}")
        print(" hold length (market-neutral mu x w book, risk-sized, net 0.0004 per round trip):")
        for k in (1, 3, 6, 12, 18):
            rk = fwd(j, k)
            relk = rk - tmean(rk)
            okk = np.isfinite(rk)
            ic = metrics.rank_ic((relk * wgt)[okk], mu[okk], ts[okk])
            print(f"   {4 * k:3d} h: IC vs rel x w {ic:+.4f} | mu x w {neutral_book(mu * wgt, relk, wgt, ts, days)}"
                  f" | sigma placebo {neutral_book(j['sigma'].to_numpy(), relk, wgt, ts, days)[:40]}")
        cols = [c for c in j.columns if "decision_logits" in c]
        a = j[cols].to_numpy().argmax(1)
        side = np.where(a == 0, 1.0, np.where(a == 1, -1.0, 0.0))
        n, nl = int((side != 0).sum()), int((side > 0).sum())
        print(f" decision: trade share {n / len(j):.3f} ({n / len(np.unique(days)):.1f}/day) long share "
              f"{nl / max(n, 1):.2f}")
        print(f"   decision relative risk-sized   {side_book(side, rel5, wgt, days)}")
        print(f"   decision absolute risk-sized   {side_book(side, r5, wgt, days)}")
        print(f"   decision absolute unit size    {side_book(side, r5, np.ones(len(j)), days)}")
        if n:
            for name, sc in (("top sigma long", j["sigma"].to_numpy()), ("top s long", s),
                             ("top |ret_1d| momentum", np.abs(j["ret_1d"].to_numpy()))):
                th = np.sort(sc)[-n]
                sd = np.where(sc >= th, 1.0, 0.0)
                if "momentum" in name:
                    sd = sd * np.sign(j["ret_1d"].to_numpy())
                print(f"   placebo {name:22s} rel {side_book(sd, rel5, wgt, days)}")
            rs = np.where(rng.random(len(j)) < n / len(j), np.where(rng.random(len(j)) < nl / n, 1.0, -1.0), 0.0)
            print(f"   placebo random (same long share) rel {side_book(rs, rel5, wgt, days)}")
