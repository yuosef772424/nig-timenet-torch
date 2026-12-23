"""Round HOLDCOIN (docs/audit/2026-12-23-holdcoin/PREREGISTERED.md): does MASTER earn on coins it was not trained on?
``python lab/xs/xs_hold.py ROOT RUNS`` once, when all 80 quarters are there.

Five trainings, each without one fifth of the coins. UNSEEN gives each coin the score of the one model that did not
train on it. SEEN gives it the score of one model that did, four such signals (the model 1, 2, 3 or 4 folds on),
averaged as P&L. The same trainings, the same coins, the same book: only having been trained on differs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_read  # noqa: E402
import xs_run as R  # noqa: E402
from xs_master import fold_of  # noqa: E402

N, SEED = 5, 6


def crossed(ranks: list[pd.DataFrame], fold: np.ndarray, step: int) -> pd.DataFrame:
    """Each coin's rank under the model of fold (its own + ``step``): 0 = the model that never saw it."""
    out = np.stack([r.to_numpy() for r in ranks])
    return pd.DataFrame(out[(fold + step) % len(ranks), :, np.arange(len(fold))].T, ranks[0].index, ranks[0].columns)


def verdict(unseen: dict, gap: tuple[float, float, float], seen: float) -> str:
    """``gap``: seen minus unseen, mean and CI90."""
    if gap[1] > 0 and unseen["net"] <= seen / 2:
        return "SEEN COINS PAY MORE"
    if unseen["lo"] > 0 and gap[1] <= 0:
        return "UNSEEN COINS PAY"
    return "UNDECIDED"


def main() -> None:
    m = X.load(sys.argv[1])
    uni, runs = X.universe(m), Path(sys.argv[2])
    parts, ranks = [xs_read.gpu_arms(runs / k, uni.index, uni.columns) for k in ("early", "judged")], []
    keys = [f"MASTER_S{SEED}_H{k}" for k in range(N)]
    missing = [(i, k) for i, p in enumerate(parts) for k in keys if k not in p]
    if missing:
        raise SystemExit(f"not complete, nothing is read: {missing}")
    for k in keys:
        ranks.append(parts[0][k].combine_first(parts[1][k]).where(uni).rank(axis=1, pct=True))
    fold, ret = fold_of(uni.columns), (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
    both = slice(R.EARLY[0], R.JUDGED[1])
    book = [B.weights(crossed(ranks, fold, s), m, uni) for s in range(N)]
    net = [B.pnl(w, m)["net"] for w in book]
    seen = sum(net[2:], net[1]) / (N - 1)
    leg = [[(w * ret).where(w * s > 0).sum(axis=1) for s in (1, -1)] for w in book]
    for name, span in (("2022-24", slice(*R.EARLY)), ("2024-26", slice(*R.JUDGED)), ("FOUR YEARS", both)):
        rows = {"UNSEEN": E.line(net[0].loc[span]), "SEEN, mean of 4": E.line(seen.loc[span]),
                **{f"SEEN, step {k}": E.line(net[k].loc[span]) for k in range(1, N)},
                "SEEN - UNSEEN": E.line((seen - net[0]).loc[span])}
        print(f"\n{name}\n" + pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
        for i, side in enumerate(("long", "short")):
            a, b = leg[0][i].loc[span] * 100, sum(leg[k][i] for k in range(1, N)).loc[span] / (N - 1) * 100
            lo, hi = B.block_ci((b - a).to_numpy())
            print(f"{side} leg before cost: unseen {a.mean():.3f}, seen {b.mean():.3f}, "
                  f"difference [{lo:.3f}, {hi:.3f}]")
    y = X.label(m, uni)
    print("\nrank IC, unseen and seen",
          [round(B.rank_ic(crossed(ranks, fold, s), y).loc[both].mean(), 4) for s in range(N)])
    gap = (seen - net[0]).loc[both].dropna().to_numpy()
    lo, hi = B.block_ci(gap)
    print("VERDICT:", verdict(E.line(net[0].loc[both]), (gap.mean() * 100, lo * 100, hi * 100),
                              seen.loc[both].mean() * 100))


if __name__ == "__main__":
    main()
