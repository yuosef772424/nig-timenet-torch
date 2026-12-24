"""Round ARCH, the failure reading (PHILOSOPHY section 3): where the finalists lose to MASTER on 2024-26.
``python why.py ROOT NAME=FOLDER:ARM:SEEDS ...``; the first is the reference.
Read after the verdict, it chooses nothing."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_read as A  # noqa: E402
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402


def main() -> None:
    root, *arms = sys.argv[1:]
    m, uni, y = A.daily(root)
    ret = m["px"].shift(-1) / m["px"] - 1
    over = ret.sub(ret.where(uni).mean(axis=1), axis=0).fillna(0.0)
    extra = over - over.clip(-0.20, 0.20)
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(uni)
    age = m["c"].notna().cumsum().where(uni)
    traded = m["qv"].rolling(30, min_periods=25).median().where(uni)
    group = {k: v.rank(axis=1, pct=True) for k, v in (("vol", vol), ("age", age), ("traded", traded))}
    y5 = y.where(uni)
    up, down = y5 > 0.4, y5 < -0.3
    ens, w, net = {}, {}, {}
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        ens[name] = E.mean_rank([A.scores(Path(folder), arm, int(s), uni, "ALL") for s in ids.split(",")])
        w[name] = B.weights(ens[name], m, uni)
        net[name] = B.pnl(w[name], m)["net"] * 100
    for span in ("E", "J"):
        k = slice(*A.SPAN[span])
        rows = {}
        for n in ens:
            s, lo, hi = ens[n].rank(axis=1, pct=True), w[n].clip(upper=0), w[n].clip(lower=0)
            r = {"net": net[n].loc[k].mean()}
            for leg, v in (("long", hi), ("short", lo)):
                part = (v * extra).loc[k]
                r[f"{leg} jump up"] = part.where(over.loc[k] > 0).sum(axis=1).mean() * 100
                r[f"{leg} jump dn"] = part.where(over.loc[k] < 0).sum(axis=1).mean() * 100
                r |= {f"{leg} {g}": float((v.abs() * p).loc[k].sum().sum()
                                          / v.abs().where(p.notna()).loc[k].sum().sum()) for g, p in group.items()}
            r["rank of up"] = float(np.nanmean(s.loc[k].where(up.loc[k]).to_numpy()))
            r["rank of dn"] = float(np.nanmean(s.loc[k].where(down.loc[k]).to_numpy()))
            r["corr vol"] = B.rank_ic(s, vol).loc[k].mean()
            for i, t in enumerate(("low", "mid", "high")):
                third = group["vol"].gt(i / 3) & group["vol"].le((i + 1) / 3)
                r[f"ic {t} vol"] = B.rank_ic(s.where(third), y.where(third)).loc[k].mean()
            rows[n] = r
        print(f"\n{span}: {int(up.loc[k].sum().sum())} coin-days up over 40 % in 5 days, "
              f"{int(down.loc[k].sum().sum())} down over 30 %")
        print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.3f}"))
    k = slice(*A.SPAN["J"])
    q = pd.DataFrame(net).loc[k]
    print("\nnet % by quarter\n" + q.groupby(q.index.to_period("Q")).sum().to_string(float_format=lambda v: f"{v:.1f}"))
    market = ret.where(uni).mean(axis=1).loc[k]
    third = pd.qcut(market, 3, labels=["market down", "flat", "up"])
    print("\nnet % a day by the market's day")
    print(q.groupby(third, observed=True).mean().to_string(float_format=lambda v: f"{v:.3f}"))
    ref, *others = ens
    for n in others:
        gain = {c: (w[c] * ret.fillna(0.0) - w[c] * m["fund"]).loc[k] * 100 for c in (n, ref)}
        diff = gain[n] - gain[ref]
        cell = diff.stack()
        print(f"\n{n} less {ref}, the worst coin-days (% of capital)")
        for (d, c), v in cell.nsmallest(12).items():
            print(f"  {d.date()} {c:16s} {v:+.2f}  coin {ret.at[d, c] * 100:+6.1f} %  "
                  f"weight {w[n].at[d, c] * 100:+.2f} against {w[ref].at[d, c] * 100:+.2f}  "
                  f"vol rank {group['vol'].at[d, c]:.2f}")
        by = diff.sum().sort_values()
        print("  by coin, worst", by.head(8).round(1).to_dict(), "best", by.tail(8).round(1).to_dict())
        days = diff.sum(axis=1).sort_values()
        print("  the 10 worst days take", round(days.head(10).sum(), 1), "the 10 best give",
              round(days.tail(10).sum(), 1), "of", round(days.sum(), 1))


if __name__ == "__main__":
    main()
