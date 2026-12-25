"""The phone app's MANY, the one that chooses its side: fold 2026Q2 of ``lab/arch/frozen_many_abs`` (branch ``claude/admiring-carson-rrcv34``).
Writes ``APP/model/many.npz`` and the proof answers of PyTorch in ``APP/model/check.npz``; with ``ROOT`` also the scores PyTorch gives the
days of 2026Q2 (``OUT/sSEED.npz``), for ``apps/xs-trader/tests/test_many_as_research.py``.
``python pack_abs.py FROZEN.npz APP LAB [ROOT OUT]``; LAB: the ``lab`` folder that holds ``arch`` and ``xs``."""
import sys
from pathlib import Path

import numpy as np
import torch

frozen, app, lab = np.load(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(lab / "arch"), str(lab / "xs")]
import arch_nets as N  # noqa: E402

Q, SEEDS = "2026Q2", (20, 21)
nets = {k: {n.split("/", 2)[2]: frozen[n] for n in frozen.files if n.startswith(f"{Q}/s{k}/") and not n.endswith("centre")} for k in SEEDS}
keep = {f"s{k}/{n}": v.astype(np.float32) for k, w in nets.items() for n, v in w.items()}
np.savez_compressed(app / "model" / "many.npz", names=frozen["names"], med=frozen[f"{Q}/med"], mad=frozen[f"{Q}/mad"],
                    centre=np.array([frozen[f"{Q}/s{k}/centre"] for k in SEEDS]), **keep)


def built(k: int):
    net = N.ARMS["many"]().eval()
    net.load_state_dict({n: torch.from_numpy(v.astype(np.float32)) for n, v in nets[k].items()})
    return net


x = np.random.default_rng(3).normal(0, 1, (30, 158)).clip(-3, 3).astype(np.float32)
b = N.blocks(torch.from_numpy(x)[:, None], torch.zeros(30, dtype=torch.long), torch.tensor([30.0]))
with torch.no_grad():
    y = np.stack([built(k)(b, None, None).mean(1).numpy() for k in SEEDS])
old = dict(np.load(app / "model" / "check.npz"))
np.savez_compressed(app / "model" / "check.npz", **old | {"many_x": x, "many_y": y})

if len(sys.argv) > 4:
    import arch_train as T
    import pandas as pd
    root, out = sys.argv[4], Path(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    data = T.Data(root, pd.Period(Q))
    days = np.flatnonzero(data.te)
    for k in SEEDS:
        net, score = built(k), np.full((len(days), data.ok.shape[1]), np.nan, np.float32)
        got = T.predict(data, {"many": net}, {"many": net.state_dict()}, days)["many"]
        for i, d in enumerate(days):
            if d in got:
                score[i, data.ok[d]] = got[d]
        np.savez(out / f"s{k}.npz", score=score)
