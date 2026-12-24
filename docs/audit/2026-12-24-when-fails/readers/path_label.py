"""Owner's question 2026-12-24: the label sees only the price five days later. How much of what happens on the way does it
miss? ``python path_label.py ROOT CACHE`` (CACHE from whenfails.py). Information, no rule; no new signal is judged."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import whenfails as W  # noqa: E402

m = W.X.load(sys.argv[1])
uni = W.X.universe(m)
t = pd.read_pickle(sys.argv[2])["res"]["MASTER"]["trades"].set_index("date").loc[W.SPANS["four years"]].reset_index()
px = m["px"]
end = lambda h: (px.shift(-h) / px - 1).where(uni)  # noqa: E731
over = {h: end(h).sub(end(h).mean(axis=1), axis=0) for h in range(1, 6)}
rank = lambda d: d.rank(axis=1, pct=True)  # noqa: E731
four = W.SPANS["four years"]
mean = sum(over.values()) / 5
c = rank(over[5]).loc[four].corrwith(rank(mean).loc[four], axis=1).mean()
print(f"rank correlation inside the day of the fifth-day return with the mean of days 1 to 5: {c:.3f}")
s = t[(t["side"] < 0) & t["shock"]]
e = over[5].to_numpy()[s["d"], s["j"]]
e, s = e[np.isfinite(e)], s[np.isfinite(e)]
print(f"MASTER's shorts that met a daily move above +20 %: {len(s)}")
for lim in (0.0, 0.10, 0.20):
    k = e <= lim
    print(f"  five-day return over the day's mean at or below {100 * lim:+.0f} %: {100 * k.mean():.0f} % of them, mean result of these "
          f"trades in the book (daily moves added up, before cost) {100 * s['gross'][k].mean():+.1f} %")
print(f"  all of them: mean result {100 * s['gross'].mean():+.1f} %")
