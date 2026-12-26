"""The phone app's MASTER that chooses its side: arm ``masterabs`` of Round LOSS080 (``lab/xs/xs_more.py`` of branch
``claude/admiring-carson-rrcv34``), fold 2026Q2, seeds 2 and 3. Writes ``APP/model/master_side.npz`` and the proof answers of PyTorch in
``APP/model/check.npz``; with ``OUT`` also the scores of the 2026Q2 days as ``OUT/sSEED.npz``.
``python pack_master_side.py ROOT RUNS APP LAB [OUT]``: RUNS holds ``masterabs_sN/2026Q2/e024.pt`` and ``e024.npz``."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

root, runs, app, lab = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
sys.path[:0] = [str(lab / "xs"), str(lab / "xs" / "frozen_masterens")]
import xs_master as M  # noqa: E402
import xs_run as R  # noqa: E402
from master import MASTER  # noqa: E402

Q, SEEDS, BACK = "2026Q2", (2, 3), 8
with tempfile.TemporaryDirectory() as tmp:
    m, uni, names, x, _ = R.prepare(root, Path(tmp))
mk = M.market(m, uni)
x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
x[~np.isfinite(x)] = np.nan
_, tr, _, te = next(f for f in R.folds(uni.index) if str(f[0]) == Q)
med, mad = R.robust_fit(x, tr)


def built(k: int):
    state = torch.load(runs / f"masterabs_s{k}" / Q / "e024.pt", map_location="cpu", weights_only=True)
    net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                 gate_input_start_index=158, gate_input_end_index=221, beta=5)
    net.load_state_dict({n: v.float() for n, v in state.items()})
    return net.eval(), {n: v.numpy() for n, v in state.items()}


keep, centre, nets = {}, [], {}
for k in SEEDS:
    nets[k], state = built(k)
    keep |= {f"s{k}/{n}": v for n, v in state.items()}             # half precision, as the research scored them
    val = np.load(runs / f"masterabs_s{k}" / Q / "e024.npz")["val"].astype(np.float64)
    centre.append(np.nanmean(np.nanmean(val, axis=1)))
np.savez_compressed(app / "model" / "master_side.npz", names=np.array(names),
                    med=med.astype(np.float32), mad=mad.astype(np.float32), centre=np.array(centre, np.float32), **keep)

probe = np.random.default_rng(5).normal(0, 1, (30, BACK, x.shape[2])).clip(-3, 3).astype(np.float32)
with torch.no_grad():
    said = np.stack([nets[k](torch.from_numpy(probe)).numpy() for k in SEEDS])
old = dict(np.load(app / "model" / "check.npz"))
np.savez_compressed(app / "model" / "check.npz", **old | {"side_x": probe, "side_y": said})
print("centre", [round(float(c), 4) for c in centre])

if len(sys.argv) > 5:
    out, u = Path(sys.argv[5]), uni.to_numpy()
    out.mkdir(parents=True, exist_ok=True)
    z = torch.from_numpy(R.robust_z(x, tr))
    days = np.flatnonzero(te)
    for k in SEEDS:
        score = np.full((len(days), u.shape[1]), np.nan, np.float32)
        with torch.no_grad():
            for i, d in enumerate(days):
                c = np.flatnonzero(u[d])
                if len(c) >= 20:
                    score[i, c] = nets[k](z[d - BACK + 1:d + 1][:, c].transpose(0, 1)).numpy()
        np.savez(out / f"s{k}.npz", score=score, coins=uni.columns.to_numpy(str), up=np.array(centre[SEEDS.index(k)]))
        same = np.load(runs / f"masterabs_s{k}" / Q / "e024.npz")["test"].astype(np.float64)
        print(f"seed {k}: largest difference from the training run's own scores {np.nanmax(np.abs(same - score)):.4f}")
