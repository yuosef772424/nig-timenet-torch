"""The weights of MANY in the phone app (``apps/xs-trader/model/many.npz``): the arm ``many`` of round ARCH (``lab/arch``, on the branch
``claude/zealous-hamilton-c9i3m3`` when this was written; it kept no weights of this arm) trained again, seeds 20 to 23, on the
fold 2026Q2 (training days up to 2025-09-25), 24 epochs, last averaged weights. Nothing was chosen.
``python many_train.py ROOT ARCH OUT train SEED`` (ROOT after ``arch_prep.py``; ARCH: the folder ``lab``; about ten minutes on one core),
then ``... pack APP``: the four files, the scaling of the training days and the proof answers of PyTorch in one file each."""
import json
import sys
from pathlib import Path

import numpy as np

root, lab, out, what, last = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5]
sys.path[:0] = [str(lab / "arch"), str(lab / "xs")]
SEEDS = (20, 21, 22, 23)

if what == "train":
    import arch_train as T
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    score, info, ema = T.train(T.Data(root, pd.Period("2026Q2")), ["many"], int(last), 24)
    np.savez(out / f"s{last}.npz", score=score["many"], **{k: v.numpy() for k, v in ema["many"].items()})
    print(last, json.dumps(info["many"]))
else:
    import arch_nets as N
    import torch
    model, nets = Path(last) / "model", {k: dict(np.load(out / f"s{k}.npz")) for k in SEEDS}
    s = np.load(out / "scale.npz")                                 # ``xs_run.robust_fit`` on the training days
    keep = {f"s{k}/{n}": v.astype(np.float32) for k, w in nets.items() for n, v in w.items() if n != "score"}
    np.savez_compressed(model / "many.npz", names=s["names"], med=s["med"], mad=s["mad"], **keep)
    x = np.random.default_rng(3).normal(0, 1, (30, 158)).clip(-3, 3).astype(np.float32)
    b, y = N.blocks(torch.from_numpy(x)[:, None], torch.zeros(30, dtype=torch.long), torch.tensor([30.0])), []
    for w in nets.values():
        net = N.ARMS["many"]().eval()
        net.load_state_dict({n: torch.from_numpy(v) for n, v in w.items() if n != "score"})
        with torch.no_grad():
            y.append(net(b, None, None).mean(1).numpy())
    z = dict(np.load(model / "check.npz"))
    np.savez_compressed(model / "check.npz", **z | {"many_x": x, "many_y": np.stack(y)})
    r = [np.where(np.isfinite(w["score"]), w["score"], np.nan) for w in nets.values()]
    import pandas as pd
    r = [pd.DataFrame(v).rank(axis=1).stack() for v in r]
    print("rank correlation of the seeds' scores", np.round(np.corrcoef(np.stack([v.to_numpy() for v in r])), 2)[0])
