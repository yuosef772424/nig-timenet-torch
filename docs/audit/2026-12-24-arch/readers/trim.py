"""Round ARCH, the owner's question (2026-12-24, after the verdict): which model is better without its worst 5 % and best
5 % of trades? ``python trim.py ROOT NAME=FOLDER:ARM:SEEDS ...``; the first is the reference.

A trade: one coin on one side, opened by one day's scores and held 5 days (a fifth of the book). Its result is in % of
capital: weight x return less funding, less its share of the fees the book paid. The trades add up to the book."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_read as A  # noqa: E402
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402


def trades(sig: pd.DataFrame, m: dict, uni: pd.DataFrame, k: slice) -> tuple[pd.DataFrame, pd.Series]:
    one = B.weights(sig, m, uni, hold=1) / B.HOLD
    gain = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0) - m["fund"]
    held = sum(gain.shift(-h).fillna(0.0) for h in range(B.HOLD))
    book = B.pnl(B.weights(sig, m, uni), m).loc[k]
    t = pd.DataFrame({"w": one.loc[k].stack(), "pnl": (one * held).loc[k].stack() * 100})
    t = t[t["w"] != 0]
    fee = -book["cost"].sum() * 100 / t["w"].abs().sum()
    t["pnl"] -= fee * t["w"].abs()
    t["ret"] = t["pnl"] / t["w"].abs()
    return t, book["net"] * 100


def main() -> None:
    root, *arms = sys.argv[1:]
    m, uni, _ = A.daily(root)
    ens = {}
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        ens[name] = E.mean_rank([A.scores(Path(folder), arm, int(s), uni, "ALL") for s in ids.split(",")])
    for span in ("ALL", "E", "J"):
        k = slice(*A.SPAN[span])
        rows, daily = {}, {}
        for n, s in ens.items():
            t, net = trades(s, m, uni, k)
            days = net.index
            r = {"trades": len(t), "book": net.mean(), "all": t["pnl"].sum() / len(days)}
            for cut in (0.01, 0.05, 0.10):
                for by in ("pnl", "ret"):
                    lo, hi = t[by].quantile([cut, 1 - cut])
                    v = t.loc[t[by].between(lo, hi), "pnl"]
                    r[f"less {cut:.0%} by {by}"] = v.sum() / len(days)
                    if (cut, by) == (0.05, "pnl"):
                        d = v.groupby(level=0).sum().reindex(days, fill_value=0.0)
                        daily[n], kept = d, v
                        r |= {"  worst 5 %": t.loc[t[by] < lo, "pnl"].sum() / len(days),
                              "  best 5 %": t.loc[t[by] > hi, "pnl"].sum() / len(days),
                              "  lo95": J.ci95(d.to_numpy())[0], "  hi95": J.ci95(d.to_numpy())[1],
                              "  won, kept": (kept > 0).mean(),
                              "  gain/loss, kept": kept[kept > 0].mean() / -kept[kept < 0].mean(),
                              "  profit factor, kept": kept[kept > 0].sum() / -kept[kept < 0].sum(),
                              "  quarters": int((d.groupby(d.index.to_period("Q")).sum() > 0).sum())}
            r |= {"won, all": (t["pnl"] > 0).mean(),
                  "long, kept": kept[t.loc[kept.index, "w"] > 0].sum() / len(days),
                  "short, kept": kept[t.loc[kept.index, "w"] < 0].sum() / len(days)}
            rows[n] = r
        ref = next(iter(ens))
        for n in list(ens)[1:]:
            d = (daily[n] - daily[ref]).to_numpy()
            rows[n] |= {"kept, less ref": d.mean(), "  d_lo95": J.ci95(d)[0], "  d_hi95": J.ci95(d)[1]}
        print(f"\n{span} {A.SPAN[span]}: % of capital a day")
        print(pd.DataFrame(rows).to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
