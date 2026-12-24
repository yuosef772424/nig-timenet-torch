"""Information for the phone desk (owner 2026-12-24: a small capital, the smallest orders, the highest leverage): PICK's trades with
equal amounts, only the ``k`` strongest a side each day, at several sizes of the whole book. ``python small.py ROOT SCORES.npz CACHE``.
The capital is lost (LIQUIDATED) when it falls by 95 %; half the maintenance margins are ignored, so the truth is a little worse."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[2] / "2026-12-24-entry-filters" / "readers"), "lab/xs"]
import entry_filters as E  # noqa: E402
import xs_pick as K  # noqa: E402

B, X, W, Z = E.B, E.X, E.W, E.Z
root = Path(sys.argv[1])
m = X.load(str(root))
uni = X.universe(m)
sig = W.load_scores(sys.argv[2], uni)[0]["MASTER"]
cut = Z.filtered(B.weights(sig, m, uni, hold=1), pd.read_pickle(sys.argv[3])["risk"]["up"])[0]
for k in (2, 3, 5, 10, 99):
    s = sig.to_numpy()
    r = [pd.DataFrame(np.where(q * cut.to_numpy() > 0, -q * s, np.nan)).rank(axis=1, method="first").to_numpy() <= k for q in (1, -1)]
    w = sum(q * a / np.maximum(a.sum(1, keepdims=True), 1) / 2 for q, a in zip((1, -1), r, strict=True))
    w = pd.DataFrame(w, cut.index, cut.columns)
    e = K.entries(w, w, m, pd.Timestamp("2022-07-01"))
    d, _ = K.results(e[e["day"] <= "2026-06-25"], m, root)
    x = d[(d["book"] == "pick") & (d["day"] <= "2026-06-25")]["net"].to_numpy()
    out = []
    for g in (1, 3, 5, 10):
        eq = np.cumprod(1 + np.maximum(g * x, -1))
        fall = 1 - eq / np.maximum.accumulate(np.r_[1, eq])[1:]
        year = [np.prod(1 + np.maximum(g * v, -1)) - 1 for v in np.array_split(x, 4)]
        out.append(f"x{g}: worst day {100 * g * x.min():+.0f} % fall {100 * fall.max():.0f} % years {' '.join(f'{100 * y:+.0f}' for y in year)}"
                   + (" LIQUIDATED" if fall.max() > .95 else ""))
    print(f"{k:2d} a side: {100 * x.mean():+.3f} % a day, Sharpe {x.mean() / x.std() * 365 ** .5:.2f} | " + " | ".join(out))
