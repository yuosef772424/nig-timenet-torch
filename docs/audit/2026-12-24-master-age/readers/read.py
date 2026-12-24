"""Round MASTERAGE, the registered reading: ``python read.py ROOT SCORES`` (SCORES written by ``score.py``)."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-24-when-fails/readers"]
import whenfails as W  # noqa: E402

B, X, R = W.B, W.X, W.R
FOUR = W.SPANS["four years"]


def ci(x: np.ndarray, lo: float = 0.025, block: int = 10) -> tuple[float, float]:
    return tuple(np.quantile(x[W.boot(x, block, 4000)].mean(axis=1), [lo, 1 - lo]))


def one(args) -> tuple[pd.Series, pd.Series]:
    sig, m, uni, y = args
    return (B.pnl(B.weights(sig, m, uni), m)["net"] * 100).loc[FOUR], B.rank_ic(sig.where(uni), y).loc[FOUR]


def main() -> None:
    m = X.load(sys.argv[1])
    uni, src = X.universe(m), Path(sys.argv[2])
    y, days = X.label(m, uni), pd.read_csv(src / "days.csv", index_col=0, parse_dates=True).index
    coins = pd.read_csv(src / "coins.csv", index_col=0).iloc[:, 0]
    qs = [pd.Period(p.stem, "Q") for p in sorted(src.glob("*.npy"))]
    assert len(qs) == 16
    sig = {q: pd.DataFrame(np.load(src / f"{q}.npy").astype(float), days, coins).reindex(uni.index, columns=uni.columns)
           for q in qs}
    t = uni.index.to_period("Q")
    fresh = sum(s.where(pd.Series(t == q, uni.index), 0.0) for q, s in sig.items())
    with ProcessPoolExecutor(4) as ex:
        res = dict(zip(["fresh", *qs], ex.map(one, [(s, m, uni, y) for s in (fresh, *sig.values())]), strict=True))
    net, ic = (pd.DataFrame({k: v[i] for k, v in res.items()}) for i in (0, 1))
    dq = net.index.to_period("Q")
    age = pd.DataFrame({v: [q.ordinal - v.ordinal for q in dq] for v in qs}, net.index)
    print(f"fresh, four years {net['fresh'].mean():+.3f} (recorded +0.053), rank IC {ic['fresh'].mean():.4f}\n")
    g = lambda f: f.groupby(dq.astype(str)).mean()  # noqa: E731
    pd.set_option("display.width", 250, "display.max_columns", 30)
    later = age.ge(0)
    print("net % a day: rows the version, columns the test quarter; only quarters the version never saw")
    print((g(net[qs].where(later)).T).round(2).astype(object).where(lambda v: v.notna(), "").to_string())
    print("\nby age in quarters, the same days for both")
    for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 7), (8, 11), (12, 15)):
        k = age.ge(lo) & age.le(hi)
        o, i = net[qs].where(k).mean(axis=1).dropna(), ic[qs].where(k).mean(axis=1).dropna()
        d = (o - net["fresh"].loc[o.index]).to_numpy()
        print(f"  {lo:2d}-{hi:2d}: days {len(o)}, net {o.mean():+.3f}, fresh {net['fresh'].loc[o.index].mean():+.3f}, difference "
              f"{d.mean():+.3f} [{ci(d)[0]:+.3f}, {ci(d)[1]:+.3f}], rank IC {i.mean():.4f}, fresh {ic['fresh'].loc[i.index].mean():.4f}")
    o = net[qs].where(age.ge(4)).mean(axis=1).dropna()
    d = (o - net["fresh"].loc[o.index]).to_numpy()
    lo, hi = ci(d)
    print(f"\nRULE 1: 4 quarters or older less fresh {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] ->",
          "AGES" if hi < 0 else "DOES NOT AGE MUCH" if lo > -0.020 else "UNDECIDED")
    n = net[qs[0]]
    e, j, (lo, hi) = n.loc[W.SPANS["2022-24"]].mean(), n.loc[W.SPANS["2024-26"]].mean(), ci(n.to_numpy(), 0.05)
    print(f"RULE 2: the oldest version alone {n.mean():+.4f} CI90 [{lo:+.4f}, {hi:+.4f}], halves {e:+.3f} {j:+.3f} ->",
          "FAILS" if n.mean() <= 0 else "HOLDS" if lo > 0 and min(e, j) > 0 else "WEAK")
    mem = age.le(-3)
    a = ic[qs].where(mem).mean(axis=1).dropna()
    b = net[qs].where(mem).mean(axis=1).dropna()
    f = ic["fresh"].loc[a.index]
    print(f"RULE 3: on days they were trained on, rank IC {a.mean():.4f}, fresh on the same days {f.mean():.4f}, memory "
          f"{(a - f).mean():+.4f}; net there {b.mean():+.3f} against fresh {net['fresh'].loc[b.index].mean():+.3f} (not a result)")
    c = g(net[qs].where(age.gt(0))).stack()
    print(f"\ncells of a later quarter: {len(c)}, above 0: {(c > 0).sum()} (the cells of one quarter are not independent)")
    every = net[qs].where(age.gt(0))
    print("each version over all later quarters, net:", {str(q): round(every[q].mean(), 3) for q in qs[:-1]})
    s = pd.DataFrame({q: sig[q].loc[FOUR].corrwith(fresh.loc[FOUR], axis=1) for q in qs}).where(age.gt(0))
    print("rank correlation with the fresh score by age:", {a: round(float(np.nanmean(s.where(age == a).to_numpy())), 2)
                                                         for a in (1, 4, 8, 12, 15)})


if __name__ == "__main__":
    main()
