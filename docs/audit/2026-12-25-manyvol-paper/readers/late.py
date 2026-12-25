"""The owner's question (2026-12-24): 2026-06-01 to 2026-11-30, the open coins, without the worst 10 and the best 10
trades. ``python late.py ROOT``. Both frozen models; a trade as in ``2026-12-24-arch/readers/trim.py``: one coin on one
side, opened by one day's scores and held 5 days (to the last day of the data)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parents[4]
sys.path[:0] = [str(HERE / "lab" / k) for k in ("arch", "xs")] + [str(HERE / "docs/audit/2026-12-24-arch/readers")]
import arch_paper as Q  # noqa: E402
import trim  # noqa: E402
import xs_jump as J  # noqa: E402
import xs_paper as P  # noqa: E402
import xs_run as R  # noqa: E402

SPAN = slice("2026-06-01", "2026-11-30")


def main() -> None:
    m, uni, names, x, _ = R.prepare(sys.argv[1], Path("."), holdout=True)
    days = np.flatnonzero((uni.index >= "2026-05-28") & (uni.index <= "2026-11-30"))
    rows, book = {}, {}
    for name, f in (("MASTER", P.signal), ("many_vol", Q.signal)):
        r = f(m, uni, x, names, days)
        t, net = trim.trades(sum(r[1:], r[0]) / len(r), m, uni, SPAN)
        book[name] = net
        n, v = len(net), t["pnl"].sort_values()
        out = {"days": n, "trades": len(v), "sum, all": v.sum(), "a day, all": v.sum() / n}
        cuts = (("10 trades", 10), ("5 %", round(len(v) * 0.05)), ("10 %", round(len(v) * 0.10)))
        for label, k in cuts:
            kept = v.iloc[k:-k]
            d = kept.groupby(level=0).sum().reindex(net.index, fill_value=0.0).to_numpy()
            lo, hi = J.ci95(d)
            out |= {f"worst {label}": v.iloc[:k].sum(), f"best {label}": v.iloc[-k:].sum(),
                    f"sum without {label}": kept.sum(), f"a day without {label}": kept.sum() / n,
                    f"  lo95 {label}": lo, f"  hi95 {label}": hi}
        out |= {"only the worst 10 removed, a day": v.iloc[10:].sum() / n, "won, all": (v > 0).mean()}
        month = t["pnl"].groupby(t.index.get_level_values(0).to_period("M")).sum()
        rows[name] = out | {f"opened in {p}": s for p, s in month.items()}
        for label, part in (("worst", v.iloc[:10]), ("best", v.iloc[:-11:-1])):
            print(f"\n{name}, the {label} 10 trades (% of capital)")
            for (d, c), g in part.items():
                w = t.at[(d, c), "w"]
                side = "long " if w > 0 else "short"
                print(f"  {d.date()} {c:16s} {side} {abs(w) * 100:.2f} % of capital  result {g:+.2f}")
    print("\n% of capital\n" + pd.DataFrame(rows).to_string(float_format=lambda a: f"{a:.4f}"))
    book["many_vol less MASTER"] = book["many_vol"] - book["MASTER"]
    for since in ("2026-06-01", "2026-07-01"):
        print(f"\nthe books from {since}, net % a day")
        for n, b in book.items():
            v = b.loc[since:].to_numpy()
            lo, hi = J.ci95(v)
            print(f"  {n:21s} {v.mean():+.3f}  CI95 [{lo:+.3f}, {hi:+.3f}]  days {len(v)}")


if __name__ == "__main__":
    main()
