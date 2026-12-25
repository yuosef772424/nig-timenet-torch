"""Round BADDAYS (../PREREGISTERED.md), the slow part once: ``python bad_prep.py ROOT CACHE.pkl`` from the repository root. The net result of a buy
and of a sell of every open coin on every day (the desk's trade), SHORTRISK's walk-forward risk and what is known at the decision."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", str(Path(__file__).parents[2] / "2026-12-24-when-fails" / "readers")]
import whenfails as W  # noqa: E402
import xs_data as X  # noqa: E402
import xs_pick as K  # noqa: E402

FIRST, LAST = pd.Timestamp("2022-07-01"), pd.Timestamp("2026-06-08")


def side(args: tuple) -> pd.DataFrame:
    q, keep, m, root, a, b = args
    e = K.entries(q * keep, q * keep, m, a)
    t = K.results(e[e["day"] <= b], m, root)[1]
    return t[t["whole"]].pivot(index="day", columns="coin", values="net")


def main() -> None:
    root = Path(sys.argv[1])
    m = X.load(str(root))
    uni = X.universe(m)
    coin, day = W.conditions(m, uni)
    x = np.stack([v.to_numpy(np.float32) for v in coin.values()]
                 + [np.repeat(v.to_numpy(np.float32)[:, None], uni.shape[1], 1) for v in day.values()], axis=2)
    k = W.Market(m, uni)
    keep = uni.astype(float).where(K.atr(m).notna(), 0.0)
    halves = [(FIRST, pd.Timestamp("2024-06-30")), (pd.Timestamp("2024-07-01"), LAST)]
    with ProcessPoolExecutor(4) as ex:
        risk = ex.submit(W.shock_risk, (x, [k.up], uni.to_numpy(), uni.index, [0]))
        got = list(ex.map(side, [(q, keep.loc[:b + 8 * X.DAY], {n: v.loc[:b + 8 * X.DAY] for n, v in m.items()}, root, a, b)
                                 for q in (1, -1) for a, b in halves]))
        risk = risk.result()[0]
    grid = [pd.concat(got[i:i + 2]).reindex(index=uni.loc[FIRST:LAST].index, columns=uni.columns) for i in (0, 2)]
    pd.to_pickle({"m": m, "uni": uni, "buy": grid[0], "sell": grid[1], "coin": coin, "day": day,
                  "risk": pd.DataFrame(risk, uni.index, uni.columns)}, sys.argv[2])
    print(grid[0].notna().sum(axis=1).describe(), 100 * grid[0].stack().mean(), 100 * grid[1].stack().mean())


if __name__ == "__main__":
    main()
