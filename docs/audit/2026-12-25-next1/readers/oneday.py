"""Round NEXT1: each arm in a book renewed every day (hold 1) beside the five-day one, before and after cost.
``python oneday.py ROOT NAME=FOLDER:ARM:SEEDS ...``; % of capital a day."""
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_read as A  # noqa: E402
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402


def main() -> None:
    root, *arms = sys.argv[1:]
    m, uni, _ = A.daily(root)
    rows = {}
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        s = E.mean_rank([A.scores(Path(folder), arm, int(i), uni, "ALL") for i in ids.split(",")])
        for hold in (5, 1):
            w = B.weights(s, m, uni, hold=hold)
            p, turn = B.pnl(w, m) * 100, w.diff().abs().sum(axis=1)
            for span in ("E", "J", "ALL"):
                k = slice(*A.SPAN[span])
                v = p["net"].loc[k]
                lo, hi = J.ci95(v.to_numpy())
                rows[f"{name}, hold {hold}, {span}"] = {"before cost": (v - p["cost"].loc[k]).mean(),
                                                        "fees": p["cost"].loc[k].mean(), "net": v.mean(), "lo95": lo,
                                                        "hi95": hi, "turnover": turn.loc[k].mean()}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
