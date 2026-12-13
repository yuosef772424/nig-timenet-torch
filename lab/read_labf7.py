"""Round LABF7 reading (after the rule): where the refuted candidates fail on fold 7. For C1 (mlp sign) and C2 (lgbm
rank), per fold 5 / 6 / 7: the mean centred 5-bar return by prediction decile (inside each timestamp), the k = 1 / 3 / 5
book's day mean, and the top-1 long's and bottom-1 short's mean. Descriptive only; fold 7 is already read."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build, feature_columns, target  # noqa: E402
from models import MODELS  # noqa: E402
from run import EMBARGO, book_days, windows  # noqa: E402

d = build()
cols = feature_columns(d, "all")
for name, model, kind, kw in [("C1 mlp sign", "mlp", "sign", {"loss": "bce"}),
                              ("C2 lgbm rank", "lgbm", "rank", {})]:
    dd = d.assign(y=target(d, kind, 5))
    for i, (lo, hi) in enumerate(windows(True)):
        if i < 5:
            continue
        tr = dd[(dd["time"] + 5 * pd.Timedelta(hours=4) < lo - EMBARGO) & dd["y"].notna()]
        te = dd[(dd["time"] >= lo) & (dd["time"] < hi) & dd["fwd5"].notna()].copy()
        m = MODELS[model](**kw).fit(tr[cols].to_numpy(np.float64), tr["y"].to_numpy(), tr["time"].to_numpy(), None)
        te["p"] = m.predict(te[cols].to_numpy(np.float64))
        te["yc"] = te["fwd5"] - te.groupby("time")["fwd5"].transform("mean")
        te["dec"] = te.groupby("time")["p"].rank(pct=True).mul(10).clip(upper=9.999).astype(int)
        dec = te.groupby("dec")["yc"].mean() * 100
        books = {k: book_days(te["p"].to_numpy(), te, 5, k).mean() * 100 for k in (1, 3, 5)}
        print(f"{name} fold {i}: decile mean % " + " ".join(f"{x:+.2f}" for x in dec.to_numpy()) +
              " | book day % " + " ".join(f"k{k} {v:+.3f}" for k, v in books.items()), flush=True)
