"""Round X3, added after it ran (PREREGISTERED.md "Round X3", amendment): X3's exact Calmar, and a placebo that
keeps the signal's persistence and turnover: TOP_LS's coin names permuted once per draw over the whole sample (the
pre-registered within-bar shuffle trades every bar, so its fees alone sink it). Usage: x3_check.py EXT_DIR PANEL"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from x3_crowd_book import calmar, prices, run

N = 50


def main(ext, panel_path):
    panel = pd.read_parquet(panel_path, columns=["TOP_LS"])
    top = panel["TOP_LS"].unstack("coin")
    px = prices(Path(ext), top.columns, top.index)
    ret = (px.shift(-1) / px - 1).where(lambda x: x.abs() < 0.5)
    ok = px.notna().to_numpy()
    top = top.where(px.notna())
    for name, kw in (("X3", {}), ("lag 6", {"lag": 6}), ("long leg", {"leg": "long"})):
        c = calmar(run(name, top, ret, show=False, **kw))
        print(f"  {name:9s} Calmar {c:.4f}", flush=True)
    x3 = calmar(run("", top, ret, show=False))
    rng = np.random.default_rng(1)
    pc = []
    for _ in range(N):
        perm = rng.permutation(top.shape[1])
        sh = pd.DataFrame(np.where(ok, top.to_numpy()[:, perm], np.nan), index=top.index, columns=top.columns)
        pc.append(calmar(run("", sh, ret, show=False)))
    pc = np.array(pc)
    print(f"  coin-permutation placebo ({N}): X3 {x3:.3f} above {np.mean(pc < x3):.0%} | median {np.median(pc):.2f} "
          f"p90 {np.quantile(pc, 0.9):.2f} max {pc.max():.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
