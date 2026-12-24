# ruff: noqa: E501
"""Before the exam is opened: how often would its rule pass if the edge is as large as in step 1? Random sets of 183
UNSEALED coins stand in for the sealed ones. ``python exam_power.py ROOT RUNS FIRST_SEED N [null]`` from the checkout's root;
``null`` puts a random signal of about the same turnover in the place of the model's."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "lab/xs")
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_run as R  # noqa: E402

m = X.load(sys.argv[1])
uni = X.universe(m)
sig, span = E.mean_rank(E.seeds(Path(sys.argv[2]), uni)), slice(R.EARLY[0], R.JUDGED[1])
for s in range(int(sys.argv[3]), int(sys.argv[3]) + int(sys.argv[4])):
    if sys.argv[5:] == ["null"]:
        z = pd.DataFrame(np.random.default_rng(1000 + s).normal(size=uni.shape), uni.index, uni.columns)
        sig = z.ewm(span=9).mean().where(uni)
    keep = np.zeros(uni.shape[1], bool)
    keep[np.random.default_rng(s).choice(uni.shape[1], 183, replace=False)] = True
    u = uni & keep
    for share in (0.10, 0.20, 0.30):
        w = B.weights(sig, m, u, share)
        n = B.pnl(w, m)["net"].loc[span]
        print("P", s, share, round(n.mean() * 100, 4), round(B.block_ci(n.to_numpy())[0] * 100, 4),
              round(n.mean() / n.std() * 365 ** 0.5, 2), round(u.loc[span].sum(axis=1).mean(), 1), round(-B.pnl(w, m)["cost"].loc[span].mean() / B.COST, 3), flush=True)
