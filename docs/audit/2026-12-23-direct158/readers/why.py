"""Why DIRECT158 does not pay (information, after its one reading): ``python why.py ROOT RUNS158 RUNSMASTER`` from the
repository root. Unsealed coins, days before 2026-07-01."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

SPANS = {"E": slice(*R.EARLY), "J": slice(*R.JUDGED), "both": slice(R.EARLY[0], R.JUDGED[1])}


def main() -> None:
    m, uni, _, _, y = R.prepare(sys.argv[1], Path("."))
    own, mas = E.seeds(Path(sys.argv[2]), uni, "direct158", (0, 1, 2)), E.seeds(Path(sys.argv[3]), uni)
    sig = {"OWN": E.mean_rank(own), "MASTER": E.mean_rank(mas)}
    sig["MIX"] = E.mean_rank(list(sig.values()))
    ret = m["px"].shift(-1) / m["px"] - 1
    basket, qv = ret.where(uni).mean(axis=1), m["qv"].rolling(30, min_periods=25).median().where(uni)
    five = (m["px"].shift(-5) / m["px"] - 1).where(uni)
    five = five.sub(five.mean(axis=1), axis=0) * 100
    third = qv.rank(axis=1, pct=True)
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(uni).rank(axis=1, pct=True)
    w = {k: B.weights(s, m, uni) for k, s in sig.items()}
    for n, s in SPANS.items():
        print(f"\n== {n}")
        up = basket.loc[s] > 0
        for k in sig:
            net, f = B.pnl(w[k], m)["net"].loc[s], five.loc[s].to_numpy()
            g, u = w[k].loc[s] * ret.loc[s].fillna(0.0), up.reindex(net.index)
            print(k, "IC", round(B.rank_ic(sig[k], y).loc[s].mean(), 4), "| net",
                  {a: round(b, 3) for a, b in E.line(net).items()}, "| long, short before cost",
                  [round(g.where(v).sum(axis=1).mean() * 100, 3) for v in (w[k].loc[s] > 0, w[k].loc[s] < 0)],
                  "| up, down days", [round(net[v].mean() * 100, 3) for v in (u, ~u)])
            ten = np.ceil(sig[k].where(uni).rank(axis=1, pct=True).loc[s] * 10).to_numpy()
            for name, how in (("medians", np.nanmedian), ("means", np.nanmean)):
                print("   decile", name, [round(float(how(f[ten == d])), 2) for d in range(1, 11)])

            def book(where: pd.DataFrame, share: float, k: str = k, s: slice = s) -> float:
                return round(B.pnl(B.weights(sig[k], m, where, share), m)["net"].loc[s].mean() * 100, 3)

            print("   share a side 5, 20, 30 %", [book(uni, q) for q in (0.05, 0.2, 0.3)], "| turnover thirds",
                  [book(uni & (third > a) & (third <= a + 1 / 3), 0.1) for a in (0, 1 / 3, 2 / 3)],
                  "| mean volatility rank of the longs, shorts",
                  [round(float(vol.where(v).loc[s].stack().mean()), 2) for v in (w[k] > 0, w[k] < 0)])
    daily = sig["OWN"].corrwith(sig["MASTER"], axis=1)
    print("\nrank correlation OWN with MASTER", {n: round(daily.loc[s].mean(), 3) for n, s in SPANS.items()})
    print("between two seeds, OWN and MASTER",
          [round(v[0].corrwith(v[1], axis=1).loc[SPANS["both"]].mean(), 3) for v in (own, mas)])
    for q in ("2025Q2", "2025Q4", "2026Q2"):
        t = pd.Period(q, "Q")
        span = slice(t.start_time, t.end_time)
        for k in ("OWN", "MASTER"):
            c = (w[k] * ret.fillna(0.0) - w[k] * m["fund"]).loc[span].sum() * 100
            side = np.sign(w[k].loc[span].sum())
            print(q, k, round(c.sum(), 1), "worst",
                  [(a, round(b, 1), "long" if side[a] > 0 else "short") for a, b in c.nsmallest(4).items()])


if __name__ == "__main__":
    main()
