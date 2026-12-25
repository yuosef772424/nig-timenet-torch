"""ARCHCAUSE: which step from MASTER to ``many_vol`` lost on 2026-07-01 to 2026-11-30 (PREREGISTERED.md beside).
``python cause.py ROOT FREEZE JUDGED [--check]``: FREEZE holds base.npz and many.npz of ``arch_freeze.py``. ``--check``
only compares the runner's scores of 2026Q2 with those of the training and reads no later day."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parents[4]
sys.path[:0] = [str(HERE / "lab" / k) for k in ("arch", "xs")] + [str(HERE / "docs/audit/2026-12-24-arch/readers")]
import arch_paper as Q  # noqa: E402
import trim  # noqa: E402
import xs_book as B  # noqa: E402
import xs_jump as J  # noqa: E402
import xs_paper as P  # noqa: E402
import xs_run as R  # noqa: E402

SPAN = slice("2026-07-01", "2026-11-30")


def neutral(s: pd.DataFrame, vol: pd.DataFrame) -> pd.DataFrame:
    """The scores less their day's linear part in the volatility rank (``lean.py`` of ARCH2)."""
    v = vol.where(s.notna())
    v = v.sub(v.mean(axis=1), axis=0)
    c = s.where(v.notna())
    return c - v.mul((c.sub(c.mean(axis=1), axis=0) * v).sum(axis=1) / (v * v).sum(axis=1), axis=0)


def main() -> None:
    root, freeze, check = sys.argv[1], Path(sys.argv[2]), "--check" in sys.argv
    m, uni, names, x, y = R.prepare(root, Path("."), holdout=not check)
    if check:
        te = np.flatnonzero((uni.index >= "2026-04-01") & (uni.index <= "2026-06-30"))
        for a in ("base", "many"):
            z = np.load(freeze / f"{a}.npz")
            for k, r in zip(Q.SEEDS, Q.signal(m, uni, x, names, te, freeze / f"{a}.npz"), strict=True):
                w = pd.DataFrame(z[f"score{k}"], uni.index[te], uni.columns).rank(axis=1, pct=True)
                print(a, k, "different cells", int((r.iloc[te].notna() != w.notna()).sum().sum()),
                      "largest rank change", round(float((r.iloc[te] - w).abs().max().max()), 5))
        return
    days = np.flatnonzero((uni.index >= "2026-06-27") & (uni.index <= "2026-11-30"))
    seeds = {"MASTER": P.signal(m, uni, x, names, days),
             **{a: Q.signal(m, uni, x, names, days, freeze / f"{a}.npz") for a in ("base", "many")},
             "many_vol": Q.signal(m, uni, x, names, days)}
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(uni).rank(axis=1, pct=True)
    sig = {n: sum(r[1:], r[0]) / len(r) for n, r in seeds.items()}
    sig["MASTER less vol"] = neutral(sig["MASTER"], vol)
    ret = m["px"].shift(-1) / m["px"] - 1
    over = ret.sub(ret.where(uni).mean(axis=1), axis=0).fillna(0.0)
    net, rows = {}, {}
    for n, s in sig.items():
        w = B.weights(s, m, uni)
        v = net[n] = B.pnl(w, m)["net"].loc[SPAN] * 100
        lo, hi = J.ci95(v.to_numpy())
        t, _ = trim.trades(s, m, uni, SPAN)
        g = t["pnl"].sort_values()
        k = round(len(g) * 0.05)
        one = [B.pnl(B.weights(r, m, uni), m)["net"].loc[SPAN].mean() * 100 for r in seeds.get(n, [])]
        rows[n] = {"days": len(v), "net": v.mean(), "lo95": lo, "hi95": hi, "ic": B.rank_ic(s, y).loc[SPAN].mean(),
                   "long": (w.clip(lower=0) * over).sum(axis=1).loc[SPAN].mean() * 100,
                   "short": (w.clip(upper=0) * over).sum(axis=1).loc[SPAN].mean() * 100,
                   "jump": J.jump_part(w, over).loc[SPAN].mean(), "corr vol": B.rank_ic(s, vol).loc[SPAN].mean(),
                   "without 5 %": g.iloc[k:-k].sum() / len(v), "won": (g > 0).mean(),
                   "seed least": min(one, default=np.nan), "seed most": max(one, default=np.nan),
                   **{str(p): q for p, q in v.groupby(v.index.to_period("M")).sum().items()}}
    print(f"{SPAN.start} to {SPAN.stop}, net % a day")
    print(pd.DataFrame(rows).to_string(float_format=lambda a: f"{a:.3f}"))
    print("\nthe steps, paired by day")
    whole = (net["many_vol"] - net["MASTER"]).mean()
    for what, a, b in (("1 our network and its training", "base", "MASTER"), ("2 last day, 16 members", "many", "base"),
                       ("3 the neutral score", "many_vol", "many"), ("all three", "many_vol", "MASTER"),
                       ("beside: MASTER's neutral score", "MASTER less vol", "MASTER")):
        d = (net[a] - net[b]).to_numpy()
        lo, hi = J.ci95(d)
        print(f"  {what:32s} {a} less {b}: {d.mean():+.3f} CI95 [{lo:+.3f}, {hi:+.3f}], "
              f"{d.mean() / whole:.0%} of the gap")
    first = [v.loc[: "2026-09-15"].mean() for v in net.values()], [v.loc["2026-09-16":].mean() for v in net.values()]
    print("\nfirst and second half\n" + pd.DataFrame(first, ["to 09-15", "after"], list(net)).to_string(
        float_format=lambda a: f"{a:.3f}"))


if __name__ == "__main__":
    main()
