"""The yardstick of DIRECT158 (information): ``python own_yardstick.py ROOT RUNS158 OUT.json`` from the repository root,
on a GPU. Our label and our epoch choice divide each move by the risk the SAME net predicts. For each of the 48
saved nets, on its validation and test days: how far that risk follows the known 60-day volatility, and the rank IC
of the score with the move as it is, divided by the net's own risk, and divided by the known volatility. No training."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = ["lab/xs", "lab/direct"]
import wide158 as D  # noqa: E402
import wide_direct as W  # noqa: E402
import xs_run as R  # noqa: E402

from nig_timenet_torch.model.architectures import ModelSettings  # noqa: E402
from nig_timenet_torch.model.heads import head_spec  # noqa: E402
from nig_timenet_torch.trainer.objectives import RISK_WEIGHT_RANGE  # noqa: E402
from nig_timenet_torch.workflow import flat_run  # noqa: E402


def main() -> None:
    root, runs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pan, rows = D.Panel158(root, dev), []
    key = head_spec("difficulty", "close").output_keys["pred"]
    for q, tr, va, te in R.folds(pan.index):
        pan.fold(tr)
        for seed in (0, 1, 2):
            folder = runs / ("early" if q < pd.Period(R.JUDGED[0], "Q") else "judged") / f"direct158_s{seed}"
            rs = W.settings(2, seed, dev, 8)
            net = flat_run.make_trainer(rs, ModelSettings("modular", rs.model.overrides), W.TARGETS, W.BARS, 159,
                                        torch.device(dev)).model
            net.load_state_dict(torch.load(folder / f"{q}.pt", map_location=dev))
            net.eval()
            row = {"q": str(q), "seed": seed, **json.loads((folder / f"{q}.json").read_text())}
            for part, days in (("val", va), ("test", te)):
                d, c = pan.rows(days, True)
                x, mu, risk = pan.inputs(d, c), np.empty(len(d)), np.empty(len(d))
                with torch.no_grad():
                    for cut in np.split(np.arange(len(d)), np.flatnonzero(np.diff(d)) + 1):
                        o = net(x[cut[0]:cut[-1] + 1])
                        mu[cut], risk[cut] = (o[k].reshape(-1).cpu().numpy() for k in ("y_close", key))
                move, known = pan.path[d, c, -1], np.log(pan.vol[d, c])
                t = pd.DataFrame({"risk": risk, "known": known, "d": d})
                g = t.groupby("d")
                w = {k: np.clip(g[k].transform(lambda v: np.exp(v).mean()) / np.exp(t[k]), *RISK_WEIGHT_RANGE)
                     for k in ("risk", "known")}
                row |= {f"{part}_risk_sd": g["risk"].std().mean(), f"{part}_known_sd": g["known"].std().mean(),
                        f"{part}_risk_known": g.apply(lambda v: v["risk"].corr(v["known"])).mean(),
                        f"{part}_ic_raw": W.day_ic(mu, move, d), f"{part}_ic_own": W.day_ic(mu, move * w["risk"], d),
                        f"{part}_ic_known": W.day_ic(mu, move * w["known"], d),
                        f"{part}_score_known": W.day_ic(mu, known, d)}
            rows.append(row)
            print(json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}), flush=True)
    out.write_text(json.dumps(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
