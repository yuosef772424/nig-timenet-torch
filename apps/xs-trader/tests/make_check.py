"""Writes model/check.npz: made-up inputs with the answers of the original PyTorch and LightGBM code (needs the project). For PANEL and IR
the answers are those of ``app/older.py`` itself: run ``test_older_as_research.py`` first."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parents[1] / "lab" / "xs" / "frozen_masterens"))
sys.path.insert(0, str(HERE))
from master import MASTER  # noqa: E402

from app import older  # noqa: E402

z, rng, y = np.load(HERE / "model" / "weights.npz"), np.random.default_rng(0), []
x = rng.normal(0, 1, (30, 8, 221)).clip(-3, 3).astype(np.float32)
x[:, :, 158:] = x[:1, :, 158:]
for k in (2, 3, 4, 5):
    net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                 gate_input_start_index=158, gate_input_end_index=221, beta=5).eval()
    net.load_state_dict({n.split("/", 1)[1]: torch.from_numpy(z[n]) for n in z.files if n.startswith(f"s{k}/")})
    with torch.no_grad():
        y.append(net(torch.from_numpy(x)).numpy())
b = lgb.Booster(model_file=str(HERE / "model" / "up_shock.txt"))
lo, hi = np.array([[90, 200], [3e6, 1e9], [0.01, 0.3], [-0.5, 0.5], [-0.8, 0.8], [-1e-3, 1e-3], [0.1, 9], [0.01, 0.8], [-0.4, 0.4],
                   [0.01, 0.08], [0.02, 0.2], [0, 0.03], [-3e-4, 3e-4]]).T
r = (lo + (hi - lo) * rng.random((500, 13))).astype(np.float32)
r[rng.random(r.shape) < 0.05] = np.nan
old = (rng.normal(0, 1, (30, 32, 7)) * [.02, .02, .02, .4, .5, .5, .6]).astype(np.float32)
kept = dict(np.load(HERE / "model" / "check.npz"))              # MANY's answers come from ``many_train.py pack``
np.savez_compressed(HERE / "model" / "check.npz", **kept | dict(x=x, y=np.stack(y), risk_x=r, risk_y=b.predict(r), old_x=old,
                    old_y=np.stack([older.forecast(old, w) for w in older.load()[0].values()])))
