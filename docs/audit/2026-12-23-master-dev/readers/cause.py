"""Why DIRECT158 earns less than MASTER (information, saved scores only): ``python cause.py ROOT RUNS158 RUNSMASTER``
from the repository root. Unsealed coins, days before 2026-07-01.
1 the paired gap; 2 the gap with every daily move over the basket clipped; 3 where the jumping coins stand in each
score; 4 per quarter, whether the scores disagree on the features their two labels disagree on (training days)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

SPANS = {"E": slice(*R.EARLY), "J": slice(*R.JUDGED), "both": slice(R.EARLY[0], R.JUDGED[1])}
JUMP = 0.20


def ci(v: pd.Series, block: int = 5) -> str:
    x = v.dropna().to_numpy()
    lo, hi = B.block_ci(x, block)
    return f"{x.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]"


def labels(m: dict, y: pd.DataFrame) -> dict[str, np.ndarray]:
    """MASTER's label (the outer 2.5 % of a day dropped) and the rank of the move divided by the 60-day volatility,
    which stands in for the risk our net predicts itself."""
    r, k = y.rank(axis=1), (0.025 * y.notna().sum(axis=1)).astype(int)
    calm = 1 / np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(y.notna())
    return {"MASTER": y.where(r.gt(k, axis=0) & r.le(y.notna().sum(axis=1) - k, axis=0)).to_numpy(),
            "OWN": (y * calm.div(calm.mean(axis=1), axis=0).clip(0.2, 5)).rank(axis=1).to_numpy()}


def tilts(x: np.ndarray, u: np.ndarray, tables: list[np.ndarray]) -> np.ndarray:
    """(days, tables, features): the correlation, inside each day, of each table with the rank of each feature."""
    out = np.full((len(x), len(tables), x.shape[2]), np.nan)
    for d in range(len(x)):
        c = np.flatnonzero(u[d])
        if len(c) < 40:
            continue
        f = pd.DataFrame(x[d, c]).rank().to_numpy()
        f = np.nan_to_num((f - np.nanmean(f, 0)) / (np.nanstd(f, 0) + 1e-9))
        for i, t in enumerate(tables):
            v = t[d, c]
            g = np.isfinite(v)
            if g.sum() >= 30:
                out[d, i] = f[g].T @ ((v[g] - v[g].mean()) / v[g].std()) / g.sum()
    return out


def main() -> None:
    m, uni, _, x, y = R.prepare(sys.argv[1], Path("."))
    sig = {"OWN": E.mean_rank(E.seeds(Path(sys.argv[2]), uni, "direct158", (0, 1, 2))),
           "MASTER": E.mean_rank(E.seeds(Path(sys.argv[3]), uni))}
    w = {k: B.weights(s, m, uni) for k, s in sig.items()}
    net = {k: B.pnl(v, m)["net"] * 100 for k, v in w.items()}
    ret = m["px"].shift(-1) / m["px"] - 1
    over = ret.sub(ret.where(uni).mean(axis=1), axis=0).fillna(0.0)
    hold = [over.shift(-i).to_numpy() for i in range(B.HOLD)]
    jumps = {"up": np.max(hold, axis=0) > JUMP, "down": np.min(hold, axis=0) < -JUMP}
    for n, s in SPANS.items():
        gap = (net["MASTER"] - net["OWN"]).loc[s]
        print(f"\n== {n}: MASTER less OWN, net % a day, blocks of 5 and 20 days", ci(gap), ci(gap, 20))
        for clip in (np.inf, 0.3, JUMP, 0.1):
            v = {k: (a * over.clip(-clip, clip)).sum(axis=1).loc[s] * 100 for k, a in w.items()}
            print(f"   gross over the basket, daily moves clipped at {clip}: OWN {v['OWN'].mean():+.3f} MASTER "
                  f"{v['MASTER'].mean():+.3f} gap {ci(v['MASTER'] - v['OWN'])}")
        for k, j in jumps.items():
            r = {a: v.where(j & uni).mean(axis=1).loc[s] for a, v in sig.items()}
            print(f"   mean score rank of the coins that jump {k} in the hold: OWN {r['OWN'].mean():.3f} MASTER "
                  f"{r['MASTER'].mean():.3f} gap {ci(r['MASTER'] - r['OWN'], 10)}")
    lab = labels(m, y)
    t = tilts(x, uni.to_numpy(), [lab["OWN"], lab["MASTER"], sig["OWN"].to_numpy(), sig["MASTER"].to_numpy()])
    print("\nover the features, corr of (OWN less MASTER score, test days) with (OWN less MASTER label, training days)")
    print({str(q): round(float(np.corrcoef(*[np.nanmean(t[k, i], 0) - np.nanmean(t[k, i + 1], 0)
                                             for k, i in ((tr, 0), (te, 2))])[0, 1]), 2)
           for q, tr, _, te in R.folds(y.index)})


if __name__ == "__main__":
    main()
