"""How far from zero is the rank IC of a signal that learned nothing? 300 random mixes of the Alpha158 features.
``python lab/xs/xs_null.py ROOT``."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).parent))
import xs_run as R  # noqa: E402

DRAWS = 300


def main() -> None:
    _, uni, names, x, y = R.prepare(sys.argv[1], Path("."))
    te = np.asarray(y.index >= R.JUDGED[0])
    z = R.robust_z(x, np.asarray(y.index < "2024-06-24"))[te]
    lab, live = y.to_numpy()[te], uni.to_numpy()[te]
    mix = np.random.default_rng(0).normal(size=(len(names), DRAWS))
    ic = []
    for d in range(len(lab)):
        k = live[d] & np.isfinite(lab[d])
        if k.sum() < 40:
            continue
        a, b = rankdata(z[d, k] @ mix, axis=0), rankdata(lab[d, k])
        a, b = a - a.mean(axis=0), b - b.mean()
        ic.append(a.T @ b / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum()))
    v = np.mean(ic, axis=0)
    print(f"{len(ic)} days, {DRAWS} random signals: mean {v.mean():.4f} sd {v.std():.4f}",
          np.quantile(v, [0.05, 0.95]).round(4))
    print({lim: round(float((abs(v) >= lim).mean()), 3) for lim in (0.01, 0.0178, 0.046)})


if __name__ == "__main__":
    main()
