"""Round MASTERAGE: every saved version of MASTER scores every day. ``python score.py ROOT RUNS OUT`` from the repository
root, on a GPU. Writes OUT/<quarter>.npy (days x coins, float16): the mean of the seeds' daily ranks. Resumes."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "lab/xs")
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402
from xs_exam import scale  # noqa: E402

root, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
xs_official.fetch("master", root)
from master import MASTER  # noqa: E402

m, uni, _, x, _ = R.prepare(root, out)
mk = M.market(m, uni)
x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
x[~np.isfinite(x)] = np.nan
u, index = uni.to_numpy(), uni.index
days = np.flatnonzero((index >= R.EARLY[0]) & (index <= R.JUDGED[1]))
first, free = days[0] - M.BACK + 1, np.ones(u.shape[1], bool)
coins = {d: torch.from_numpy(np.flatnonzero(u[d])).cuda() for d in days}
index.to_series().to_csv(out / "days.csv")
pd.Series(uni.columns).to_csv(out / "coins.csv")
for q, tr, _, te in R.folds(index):
    if (out / f"{q}.npy").exists():
        continue
    t0 = time.time()
    z = torch.from_numpy(scale(x, tr, free, np.arange(first, days[-1] + 1))).cuda()
    span, ranks = "early" if q < pd.Period(R.JUDGED[0], "Q") else "judged", []
    for s in (2, 3, 4, 5):
        net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                     gate_input_start_index=158, gate_input_end_index=221, beta=5).cuda()
        folder = runs / span / f"master_s{s}"
        net.load_state_dict(torch.load(folder / f"{q}.pt", map_location="cuda"))
        net.eval()
        got = torch.full((len(index), u.shape[1]), float("nan"), device="cuda")
        with torch.no_grad():
            for d in days:
                got[d, coins[d]] = net(z[d - first - M.BACK + 1:d - first + 1][:, coins[d]].transpose(0, 1))
        got = got.cpu().numpy()
        old, new = np.load(folder / f"{q}.npy"), got[te]
        k = np.isfinite(old)
        assert (k == np.isfinite(new)).all()
        rho = pd.Series(old[k]).corr(pd.Series(new[k]), method="spearman")
        assert rho > 0.999, (q, s, rho)
        ranks.append(pd.DataFrame(got).rank(axis=1, pct=True).to_numpy(np.float32))
    np.save(out / f"{q}.npy", np.mean(ranks, axis=0).astype(np.float16))
    print(q, "saved scores come back, last seed's rank correlation", round(rho, 6), f"{time.time() - t0:.0f} s", flush=True)
print("DONE", flush=True)
