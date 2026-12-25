"""The forecasts of ``frozen_many_abs`` on every day of 2023Q1 .. 2026Q2, by the app's own forward pass (``apps/xs-trader/app/many.py``),
for ``docs/audit/2026-12-24-pick/readers/records.py``: ``OUT/QUARTER_sSEED.npy`` (days x coins of the universe, the raw forecast) and
``OUT/centres.json``. ``python scores_abs.py ROOT FROZEN.npz LAB OUT`` from the repository root."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, frozen, lab, out = sys.argv[1], np.load(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path[:0] = [str(lab / "xs"), "apps/xs-trader"]
import xs_data as X  # noqa: E402
import xs_run as R  # noqa: E402
from app import many as N  # noqa: E402

out.mkdir(parents=True, exist_ok=True)
m, uni, names, x, _ = R.prepare(root, out)
assert names == [str(n) for n in frozen["names"]]
vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().to_numpy()
ok = uni.to_numpy() & np.isfinite(vol) & (np.nan_to_num(vol) > 0)          # as ``lab/arch/arch_prep.py``
ok[:8] = False
centres = {}
for q in pd.period_range("2023Q1", "2026Q2", freq="Q"):
    days = np.flatnonzero((uni.index >= q.start_time) & (uni.index <= q.end_time))
    med, mad = frozen[f"{q}/med"], frozen[f"{q}/mad"]
    for seed in (20, 21):
        w = {n.split("/", 2)[2]: frozen[n].astype(np.float32) for n in frozen.files
             if n.startswith(f"{q}/s{seed}/") and not n.endswith("centre")}
        score = np.full((len(days), ok.shape[1]), np.nan, np.float32)
        for i, d in enumerate(days):
            c = np.flatnonzero(ok[d])
            if len(c) >= 5:
                z = np.nan_to_num(np.clip((x[d, c] - med) / mad, -3, 3)).astype(np.float16).astype(np.float32)
                score[i, c] = N.forecast(z, w)
        np.save(out / f"{q}_s{seed}.npy", score)
        centres.setdefault(str(q), {})[f"s{seed}"] = float(frozen[f"{q}/s{seed}/centre"])
    print(q, flush=True)
(out / "centres.json").write_text(json.dumps(centres))
