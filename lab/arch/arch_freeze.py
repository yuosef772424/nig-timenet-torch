"""Train one arm on one fold and keep its weights: ``python lab/arch/arch_freeze.py ROOT OUT.npz ARM SEEDS QUARTERS``
(comma lists; with several quarters OUT holds ``{q}``, and a quarter already there is skipped).
The training is ``arch_train.train`` unchanged. OUT.npz holds the averaged weights of each seed (``s20/fc``), the input
scaling of the fold's training days, the feature names and the scores of the quarter, which must be those judged."""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parents[1] / "xs")]
import arch_train as T  # noqa: E402
import xs_run as R  # noqa: E402


def main() -> None:
    root, out, arm, seeds, quarters = sys.argv[1:]
    seeds, quarters = seeds.split(","), [pd.Period(q) for q in quarters.split(",")]
    if len(quarters) > 1 and "{q}" not in out:
        raise SystemExit("several quarters need {q} in OUT")
    with tempfile.TemporaryDirectory() as tmp:
        _, uni, names, x, _ = R.prepare(root, Path(tmp))
    for q in quarters:
        to = Path(out.replace("{q}", str(q)))
        if to.exists():
            continue
        data = T.Data(root, q, "cuda" if torch.cuda.is_available() else "cpu")
        if not uni.index.equals(data.days):
            raise SystemExit("the days are not those of the prepared inputs")
        keep = {}
        for s in seeds:
            grids, info, ema = T.train(data, [arm], int(s), 24)
            keep |= {f"s{s}/{k}": v.cpu().numpy() for k, v in ema[arm].items()} | {f"score{s}": grids[arm]}
            print(time.strftime("%T"), q, arm, s, json.dumps(info[arm]), flush=True)
        end = int(np.flatnonzero(data.te)[-1]) + 1
        med, mad = R.robust_fit(x[:end], data.tr[:end])
        part = to.with_name(to.name + ".part.npz")
        np.savez(part, med=med, mad=mad, names=np.array(names), arm=arm, quarter=str(q),
                 last_train_day=str(data.days[data.tr][-1].date()), **keep)
        part.replace(to)


if __name__ == "__main__":
    main()
