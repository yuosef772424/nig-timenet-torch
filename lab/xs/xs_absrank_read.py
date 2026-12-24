"""The reading of Round ABSRANK (docs/audit/2026-12-24-absrank/PREREGISTERED.md): training on the coin's own move.
``python lab/xs/xs_absrank_read.py ROOT RUNS LONGTRAIN SEEDS [--look]``."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402
import xs_read  # noqa: E402

ARMS, STOP = {"NONE": "direct158absnone", "REAL": "direct158absreal", "OWN": "direct158absown"}, 0.0


def main() -> None:
    root, runs, base = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    ids, look = tuple(int(s) for s in sys.argv[4].split(",")), "--look" in sys.argv
    m = X.load(root)
    uni, four = X.universe(m), J.SPANS["four years"]
    y = X.label(m, uni)
    one = {"NOW": E.seeds(base, uni, "direct158mse", ids)}
    for a, name in ARMS.items():
        if all(len(list((runs / k / f"{name}_s{s}").glob("*.npy"))) == 8 for k in ("early", "judged") for s in ids):
            one[a] = E.seeds(runs, uni, name, ids)
    sig = {k: E.mean_rank(v) for k, v in one.items()}
    vol = np.log(m["c"]).diff().rolling(30, min_periods=20).std().where(uni)
    fifth = np.ceil(vol.rank(axis=1, pct=True) * 5)

    def net(s: pd.DataFrame) -> pd.Series:
        return B.pnl(B.weights(s, m, uni), m)["net"].loc[four] * 100

    day, table = {k: net(s) for k, s in sig.items()}, {}
    for k, s in sig.items():
        x = day[k]
        row = E.line(x / 100)
        table[k] = {**{q: row[q] for q in ("net", "lo", "hi", "sr_year", "maxdd", "q")},
                    **{n: x.loc[p].mean() for n, p in list(J.SPANS.items())[:2]},
                    "rank IC": B.rank_ic(s, y).loc[four].mean(), "with NOW": x.corr(day["NOW"]),
                    "wildness": B.rank_ic(s, vol).loc[four].mean()}
    print(f"seeds {ids}; net in % a day\n" + pd.DataFrame(table).T.round(3).to_string())
    print("single seeds", {k: [round(float(net(s).mean()), 3) for s in v] for k, v in one.items()})
    change = {}
    for a, b in (("NONE", "NOW"), ("REAL", "NOW"), ("OWN", "NOW"), ("REAL", "NONE"), ("OWN", "NONE"), ("OWN", "REAL")):
        if a in day and b in day:
            d = (day[a] - day[b]).dropna().to_numpy()
            change[a, b] = (d.mean(), *J.ci95(d))
            print(f"{a} less {b}: {d.mean():+.3f} CI95 [{change[a, b][1]:+.3f}, {change[a, b][2]:+.3f}]")
    print("\nTHE FORECAST ITSELF (information): sizes in units of the head; market = the day's mean")
    basket = y.mean(axis=1)
    for a in [k for k in ARMS if k in one]:
        raw = []
        for s in ids:
            parts = [xs_read.gpu_arms(runs / k, uni.index, uni.columns, ARMS[a]) for k in ("early", "judged")]
            key = f"{ARMS[a]}_s{s}".upper()
            raw.append(parts[0][key].combine_first(parts[1][key]).where(uni).loc[four])
        f = sum(raw) / len(raw)
        lean = [float(f.where(fifth.loc[four] == q).stack().mean()) for q in range(1, 6)]
        up, when = (f > 0).sum().sum() / f.count().sum(), f.mean(axis=1).corr(basket, method="spearman")
        print(f"  {a}: mean forecast calm .. wild {np.round(lean, 3)}; forecasts above 0 {up:.0%}; its mean of the day "
              f"with the market's next 5 days {when:+.3f}")
    if look:
        print("LOOK:", {a: "GO ON" if day[a].mean() > STOP else "STOP" for a in ARMS if a in day})
        return
    print()
    for a in [k for k in ARMS if k in one]:
        mean, lo, hi = change[a, "NOW"]
        print(f"VERDICT {a}:", "BETTER THAN OURS (if the nine rules pass)" if lo > 0 else "WORSE" if hi < 0 else
              "NO BETTER" if mean <= 0 else "BETTER, NOT PROVEN")


if __name__ == "__main__":
    main()
