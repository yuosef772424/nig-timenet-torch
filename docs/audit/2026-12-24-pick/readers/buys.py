"""Information (owner 2026-12-24: the best model for buys, the top 5 %): MASTER's highest-ranked coins bought alone, 2022-07-01 ..
2026-06-20, equal amounts, entry 04:00 UTC, held five days or until 3 ATR. ``python buys.py ROOT SCORES.npz``. % a trade after cost and
funding, by year; ``less basket``: less the mean of all judged coins over the same five days."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[2] / "2026-12-24-entry-filters" / "readers"), "lab/xs"]
import entry_filters as E  # noqa: E402
import xs_pick as K  # noqa: E402

X, W = E.X, E.W
root = Path(sys.argv[1])
m = X.load(str(root))
uni = X.universe(m)
sig = W.load_scores(sys.argv[2], uni)[0]["MASTER"]
basket = X.label(m, uni).mean(axis=1)
rank = sig.rank(axis=1, ascending=False)
n = sig.notna().sum(axis=1)
start = pd.Timestamp("2022-07-01")
for name, keep in (("all coins", rank.notna()), ("top 20 %", rank.le(n * .2, axis=0)), ("top 10 %", rank.le(n * .1, axis=0)),
                   ("top 5 %", rank.le(n * .05, axis=0)), ("top 3 coins", rank <= 3)):
    w = keep.astype(float).div(keep.sum(axis=1).clip(lower=1), axis=0)
    e = K.entries(w, w, m, start)
    t = K.results(e[(e["day"] <= "2026-06-20")], m, root)[1]
    t = t[t["whole"]]
    day = t.groupby("day")["net"].mean() * 100
    over = day - basket.reindex(day.index) * 100
    year = (day.index - start).days // 365.25
    b = np.random.default_rng(0)                                   # blocks of 20 days
    k = [over.to_numpy()[(b.integers(0, len(over) - 20, len(over) // 20)[:, None] + np.arange(20)).ravel()].mean() for _ in range(2000)]
    book = np.array([day.reindex(day.index - pd.Timedelta(days=i)).to_numpy() for i in range(1)])[0] / 5
    eq = 1 + np.cumsum(book) / 100
    print(f"{name:12s} trades {len(t):6d} win {100 * (t['net'] > 0).mean():.0f} % net {day.mean():+.2f} by year "
          + " ".join(f"{v:+.2f}" for v in day.groupby(year).mean()) + f" | less basket {over.mean():+.2f} [{np.quantile(k, .05):+.2f}, "
          f"{np.quantile(k, .95):+.2f}] by year " + " ".join(f"{v:+.2f}" for v in over.groupby(year).mean())
          + f" | a fifth a day: {book.sum() / 3.97:+.0f} % a year, largest fall {100 * (1 - eq / np.maximum.accumulate(eq)).max():.0f} %")
