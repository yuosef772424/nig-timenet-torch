"""Round LOSS080: the nets of part C in one file. ``python -W ignore .../freeze_abs.py ROOT RUNS OUT.npz [ARM=manyabs]`` from the repository root.
OUT holds for every quarter q and seed s: ``q/s/KEY`` (averaged weights after epoch 24, half precision), ``q/s/centre`` (the mean forecast of
its validation days) and for every quarter ``q/med``, ``q/mad`` (input scaling, fitted on its training days), ``names`` (the 158 inputs).
Before it is written, the scores of every quarter are computed again from the file's own weights and compared with the recorded ones."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = ["lab/arch", "lab/xs"]
import arch_train as T  # noqa: E402
import xs_run as R  # noqa: E402

root, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
arm = sys.argv[4] if len(sys.argv) > 4 else "manyabs"
torch.set_num_threads(4)
with tempfile.TemporaryDirectory() as tmp:
    _, uni, names, x, _ = R.prepare(root, Path(tmp))
keep, worst = {"names": np.array(names), "arm": arm}, 0.0
for q, tr, _, te in R.folds(uni.index):
    end = int(np.flatnonzero(te)[-1]) + 1
    keep[f"{q}/med"], keep[f"{q}/mad"] = (v.astype(np.float32) for v in R.robust_fit(x[:end], tr[:end]))
    data = T.Data(root, q)
    for w in sorted(runs.glob(f"{arm}_s*")):
        s, state = w.name.split("_")[1], torch.load(w / str(q) / "e024.pt", map_location="cpu", weights_only=True)
        old = np.load(w / str(q) / "e024.npz")
        keep |= {f"{q}/{s}/{k}": v.numpy() for k, v in state.items()}
        keep[f"{q}/{s}/centre"] = np.float32(np.nanmean(np.nanmean(old["val"].astype(np.float64), axis=1)))
        net = T.N.ARMS["many"]()
        got = T.predict(data, {"many": net}, {"many": {k: v.float() for k, v in state.items()}}, np.flatnonzero(te)[::10])["many"]
        for d, p in got.items():
            was = old["test"][d - np.flatnonzero(te)[0]][data.ok[d]].astype(np.float64)
            worst = max(worst, float(np.abs(was - p).max()))
    print(q, "largest difference so far", round(worst, 5), flush=True)
if worst > 0.02:
    raise SystemExit("the file does not give the recorded scores")
np.savez_compressed(out, **keep)
print(out, out.stat().st_size, "bytes; standard spread of a day's scores", round(float(np.nanstd(old["test"].astype(np.float64), axis=1).mean()), 3))
