"""Round PROB: are the probabilities true, and what do they say? ``python prob.py ROOT NAME=FOLDER:ARM:SEEDS ...`` for
arms of ``arch_nets.PROB``. The probability is the mean of the seeds'; the share of a side in the span itself (the best
constant, known only afterwards) is what the Brier skill compares with."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_nets as N  # noqa: E402
import arch_read as A  # noqa: E402

EDGES = [0, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 1]


def auc(p: np.ndarray, up: np.ndarray) -> float:
    r, k = pd.Series(p).rank().to_numpy(), up.sum()
    return (r[up].sum() - k * (k + 1) / 2) / (k * (len(up) - k)) if 0 < k < len(up) else np.nan


def numbers(p: pd.DataFrame, move: pd.DataFrame, side: str) -> tuple[dict, pd.DataFrame]:
    """The check of one span; rows without a probability or a five-day move are left out."""
    move = move.where(p.notna())
    p = p.where(move.notna())
    up = move > (move.median(axis=1) if side.startswith("win") else pd.Series(0.0, move.index)).to_numpy()[:, None]
    at = p.notna().to_numpy()
    a, b, r = p.to_numpy()[at], up.to_numpy()[at], move.to_numpy()[at]
    t = pd.DataFrame({"p": a, "up": b, "move": r}).groupby(np.digitize(a, EDGES[1:-1])).agg(
        rows=("p", "size"), said=("p", "mean"), rose=("up", "mean"), median_move=("move", "median"))
    t.index = [f"{EDGES[k]:.2f}-{EDGES[k + 1]:.2f}" for k in t.index]
    day = [auc(p.to_numpy()[k][at[k]], up.to_numpy()[k][at[k]]) for k in np.flatnonzero(at.sum(1) >= 5)]
    mean, whole = p.mean(axis=1), move.median(axis=1)
    return {"rows": len(a), "share up": b.mean(), "mean p": a.mean(), "brier": ((a - b) ** 2).mean(),
            "skill": 1 - ((a - b) ** 2).mean() / (b.mean() * (1 - b.mean())),
            "ece": (t["rows"] * (t["said"] - t["rose"]).abs()).sum() / len(a), "hit": ((a > 0.5) == b).mean(),
            "auc in a day": np.nanmean(day), "auc of all": auc(a, b),
            "day's mean p and the market": mean.corr(whole, method="spearman")}, t


def main() -> None:
    root, *arms = sys.argv[1:]
    m, uni, _ = A.daily(root)
    path, rows = [m["px"].shift(-k) / m["px"] - 1 for k in range(1, 6)], {}
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        move = sum(path) / 5 if N.PROB[arm] == "win_mean" else path[-1]
        for span in ("E", "J"):
            one = [A.raw(Path(folder), arm, int(s), uni, span) for s in ids.split(",")]
            k = slice(*A.SPAN[span])
            rows[f"{name} {span}"], t = numbers((sum(one) / len(one)).loc[k], move.loc[k], N.PROB[arm])
            print(f"\n{name}, {span}: P({N.PROB[arm]}) said against what happened\n"
                  + t.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n" + pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
