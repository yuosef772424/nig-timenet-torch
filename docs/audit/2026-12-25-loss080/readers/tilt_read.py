"""Round LOSS080, part C (../PREREGISTERED.md): does the arm that keeps the day's mean in its label know the market's side?
``python -W ignore docs/audit/2026-12-25-loss080/readers/tilt_read.py CACHE.pkl RUNS RECORDED_DIR [EPOCH=24] [ARM=manyabs]`` from the repository root.
RUNS holds ``ARM_sSEED/QUARTER/eNNN.npz``. % a trade, the mean over the trades entered on a day."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers"]
import bad_read as Q  # noqa: E402
import xs_run as R  # noqa: E402

SHARE = 0.20


def runs_of(root: Path, arm: str, epoch: int, uni: pd.DataFrame) -> tuple[list, list, dict]:
    """By seed: the test forecasts, and each day's centre (the mean forecast of the validation days of its quarter)."""
    out, mid, have = [], [], {}
    for s in sorted(root.glob(f"{arm}_s*")):
        z, c = pd.DataFrame(np.nan, uni.index, uni.columns), pd.Series(np.nan, uni.index)
        for q, _, _, te in R.folds(uni.index):
            f = s / str(q) / f"e{epoch:03d}.npz"
            if not f.exists():
                continue
            g = np.load(f)
            z.iloc[np.flatnonzero(te)] = g["test"].astype(np.float64)
            c.iloc[np.flatnonzero(te)] = np.nanmean(np.nanmean(g["val"].astype(np.float64), axis=1))
            have[s.name] = have.get(s.name, 0) + 1
        out.append(z.where(uni))
        mid.append(c)
    return out, mid, have


def book(sig: pd.DataFrame, f: pd.Series, gain: dict, ok: pd.DataFrame, risk: pd.DataFrame) -> pd.Series:
    """A fifth of the coins a day: the share ``f`` of them bought from the top, the rest sold from the bottom."""
    s = sig.where(ok)
    n = np.round(s.notna().sum(axis=1) * SHARE)
    kb = np.round(n * f).to_numpy()[:, None]
    ks = n.to_numpy()[:, None] - kb
    buy = s.rank(axis=1, ascending=False, method="first").to_numpy() <= kb
    sell = s.rank(axis=1, method="first").to_numpy() <= ks
    r = risk.where(sell).rank(axis=1, pct=True, method="first").to_numpy()
    sell &= ~((r > 1 - Q.DROP) & (sell.sum(1, keepdims=True) >= 5))
    x = gain["buy"].where(buy).fillna(0) + gain["sell"].where(sell).fillna(0)
    return (x.sum(axis=1) / (buy.sum(1) + sell.sum(1))).where(n > 0)


def main() -> None:
    c = pd.read_pickle(sys.argv[1])
    uni, days = c["uni"], c["buy"].index
    gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
    ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
    market = gain["buy"].where(ok).mean(axis=1)
    many = Q.scores(sys.argv[3], uni)[0].loc[days]
    epoch = int(sys.argv[4]) if len(sys.argv) > 4 else 24
    arm = sys.argv[5] if len(sys.argv) > 5 else "manyabs"
    old = arm.removesuffix("abs").upper()
    z, mid, have = runs_of(Path(sys.argv[2]), arm, epoch, uni)
    print(f"epoch {epoch}, quarters by seed {have}")
    up = sum((v.gt(m, axis=0).where(v.notna())).mean(axis=1) for v, m in zip(z, mid, strict=True)).loc[days] / len(z)
    level = sum(v.mean(axis=1) - m for v, m in zip(z, mid, strict=True)).loc[days] / len(z)
    sig = sum(v.rank(axis=1, pct=True) for v in z).loc[days] / len(z)
    print(f"share of the coins it calls up: mean {100 * up.mean():.0f} %, 10th to 90th day {100 * up.quantile(.1):.0f} to {100 * up.quantile(.9):.0f} %; "
          f"coins that rose: mean {100 * (gain['buy'] > 0).where(ok).mean(axis=1).mean():.0f} %")
    j = level.notna() & market.notna()
    print("day's mean forecast against the market's next five days, rank correlation [CI95]:", *(
        f"{h} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for h, s in {"all": slice(None), **Q.HALVES}.items()
        for v in [Q.boot_corr(level[j].loc[s].to_numpy(), market[j].loc[s].to_numpy(), 0.95)]))
    half = pd.Series(0.5, days)
    books = {"TILT": book(sig, up, gain, ok, risk), "FIXED": book(sig, half, gain, ok, risk), old: book(many, half, gain, ok, risk)}
    rows = {}
    for k, x in books.items():
        x, (share, longest) = x[j], Q.in_runs(x[j])
        rows[k] = {"net": x.mean(), **{h: x.loc[s].mean() for h, s in Q.HALVES.items()}, "spread": x.std(), "days lost %": 100 * (x < 0).mean(),
                   "in runs of 5+ %": share, "longest": longest, "worst run": Q.runs(x)["sum"].min(), "corr. with the market": x.corr(market)}
    t = pd.DataFrame(rows).T
    print(t.round(2).to_string())
    good = all(t.loc["TILT", h] > t.loc[["FIXED", old], h].max() for h in Q.HALVES) and t.loc["TILT", "worst run"] >= t.loc[["FIXED", old], "worst run"].max()
    print("TILT", "PASSES" if good else "FAILS")


if __name__ == "__main__":
    main()
