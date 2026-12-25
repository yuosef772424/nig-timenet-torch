"""Round LOSS080, part C, checks added AFTER its verdict was read (labelled so in the note): is the market forecast of ``manyabs`` a leak
or luck? ``python -W ignore docs/audit/2026-12-25-loss080/readers/tilt_check.py CACHE.pkl RUNS MANY_DIR`` from the repository root."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers", "docs/audit/2026-12-25-loss080/readers"]
import bad_read as Q  # noqa: E402
import tilt_read as T  # noqa: E402


def main() -> None:
    c = pd.read_pickle(sys.argv[1])
    m, uni, days = c["m"], c["uni"], c["buy"].index
    gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
    ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
    z, mid, _ = T.runs_of(Path(sys.argv[2]), "manyabs", 24, uni)
    level = sum(v.mean(axis=1) - k for v, k in zip(z, mid, strict=True)) / len(z)
    up = sum((v.gt(k, axis=0).where(v.notna())).mean(axis=1) for v, k in zip(z, mid, strict=True)).loc[days] / len(z)
    sig = sum(v.rank(axis=1, pct=True) for v in z).loc[days] / len(z)
    many = Q.scores(sys.argv[3], uni)[0].loc[days]
    px, r = m["px"], np.log(m["c"]).diff().where(uni).mean(axis=1)

    print("1. LEAK? rank correlation of the day's forecast with the market's move over each single day after the entry (1 = the first), and before it")
    one = {k: (px.shift(-k) / px.shift(1 - k) - 1).where(uni).mean(axis=1) for k in range(-4, 13)}
    print("  ", " ".join(f"{k:+d}:{level.loc[days].corr(v.loc[days], method='spearman'):+.3f}" for k, v in one.items()))
    print("   the five days that start 0, 1, 2, 3, 5, 10 days after the entry:", " ".join(
        f"{level.loc[days].corr((px.shift(-5 - k) / px.shift(-k) - 1).where(uni).mean(axis=1).loc[days], method='spearman'):+.3f}" for k in (0, 1, 2, 3, 5, 10)))

    book = lambda f, s=sig: T.book(s, f, gain, ok, risk).dropna()  # noqa: E731
    real, half = book(up), book(pd.Series(0.5, days))
    print(f"\n2. LUCK? TILT {real.mean():+.2f} % a trade; the same choice with the share f taken from another time (every shift from 30 days on, step 7)")
    shifts = range(30, len(days) - 30, 7)
    null = np.array([book(pd.Series(np.roll(up.to_numpy(), k), days)).mean() for k in shifts])
    print(f"   {len(null)} copies: mean {null.mean():+.2f}, highest {null.max():+.2f}; the real one is above {100 * (null < real.mean()).mean():.0f} %")

    print("\n3. BY QUARTER, % a trade: TILT, FIXED; share called up; all buys")
    market, q = gain["buy"].where(ok).mean(axis=1), days.to_period("Q")
    t = pd.DataFrame({"TILT": real, "FIXED": half, "called up %": 100 * up, "all buys": market}).groupby(q).mean().round(2)
    t["IC in the quarter"] = [round(level.loc[days][q == k].corr(market[q == k], method="spearman"), 2) for k in t.index]
    print(t.T.to_string())
    best = (real - half).sort_values()
    print(f"   TILT less FIXED {best.mean():+.2f}; without its best 5 % of days {best.iloc[:-len(best) // 20].mean():+.2f}; without the best and the worst 5 % {best.iloc[len(best) // 20:-len(best) // 20].mean():+.2f}")

    print("\n4. SEEDS and the CENTRE: rank correlation with the market, TILT % a trade")
    for i, (v, k) in enumerate(zip(z, mid, strict=True)):
        f = v.gt(k, axis=0).where(v.notna()).mean(axis=1).loc[days]
        print(f"   seed {i}: {(v.mean(axis=1) - k).loc[days].corr(market, method='spearman'):+.3f}, {book(f, v.rank(axis=1, pct=True).loc[days]).mean():+.2f}")
    raw = sum(v.mean(axis=1) for v in z).loc[days] / len(z)
    f0 = (sum(z) / len(z)).gt(0).where(z[0].notna()).mean(axis=1).loc[days]
    print(f"   no centre (above 0 = up): {raw.corr(market, method='spearman'):+.3f}, {book(f0).mean():+.2f}, called up {100 * f0.mean():.0f} %")

    print("\n5. WHAT DOES IT FOLLOW? rank correlation of the forecast with the market's past move, its volatility, and what is left without them")
    past = {f"{k} d": r.rolling(k).sum() for k in (1, 3, 5, 10, 20, 30, 60)} | {"vol 20 d": r.rolling(20).std(), "BTC 30 d": np.log(m["c"]["BTCUSDT"]).diff(30)}
    p = pd.DataFrame(past).loc[days]
    print("  ", " ".join(f"{k}: {level.loc[days].corr(v, method='spearman'):+.2f} (its own with the market {v.corr(market, method='spearman'):+.2f});" for k, v in p.items()))
    a = pd.concat([level.loc[days].rename("f"), p, market.rename("y")], axis=1).dropna().rank()
    x = np.c_[np.ones(len(a)), a[list(p)]]
    rest = a["f"] - x @ np.linalg.lstsq(x, a["f"], rcond=None)[0]
    print(f"   the part of the forecast that these nine do not explain, with the market: {rest.corr(a['y'], method='spearman'):+.3f}")

    print("\n6. ONE SIDE A DAY AS THE OWNER TRADES: books of a fifth of the coins")
    size = (2 * up - 1).abs()
    rows = {"TILT": real, "FIXED": half, "MANY half and half": book(pd.Series(0.5, days), many), "MANY's order, TILT's share": book(up, many),
            "TILT, only days of 80 % agreement": real[(up > .8) | (up < .2)], "all buys if most are called up, else all sells": gain["buy"].where(ok).mean(axis=1).where(up > .5, gain["sell"].where(ok).mean(axis=1)).dropna(),
            "days it is between": real[size < .6]}
    print(pd.DataFrame({k: {"days": len(x), "net": x.mean(), **{h: x.loc[s].mean() for h, s in Q.HALVES.items()}, "spread": x.std(), "days lost %": 100 * (x < 0).mean(),
                            "longest": Q.in_runs(x)[1], "worst run": Q.runs(x)["sum"].min()} for k, x in rows.items()}).T.round(2).to_string())


if __name__ == "__main__":
    main()
