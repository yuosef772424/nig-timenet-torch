"""MIRRORFILTER (PREREGISTERED.md in this folder). Usage: python mirror_filter.py ROWS_DIR OUT_JSON"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nig_timenet_torch.stats import metrics

COST = 0.0008


def _filters(d: pd.DataFrame) -> dict[str, np.ndarray]:
    cons = (np.sign(d["mu"]) != np.sign(d["mu_m"])).to_numpy()
    g = d.groupby("timestamp")
    share = pd.Series(cons, index=d.index).groupby(d["timestamp"]).transform("mean")
    rank = g["mu"].transform(lambda s: s.abs().rank(ascending=False, pct=True))
    top = (rank <= share).to_numpy()
    return {"ALL": np.ones(len(d), bool), "CONS": cons, "TOPMU": top, "BOTH": cons & top}


def _read(d: pd.DataFrame, keep: np.ndarray) -> dict:
    k = d[keep]
    scored = k["y"] != 0        # a label exactly at its timestamp's median (3-4 % of rows) has no direction
    acc = float((np.sign(k["mu"][scored]) == np.sign(k["y"][scored])).mean())
    ic = float(metrics.rank_ic(k["y"].to_numpy(), k["mu"].to_numpy(), pd.DatetimeIndex(k["timestamp"]).asi8))
    spreads = []
    for _, t in k.groupby("timestamp"):
        if len(t) < 10:
            continue
        q = t["mu"].rank(pct=True)
        spreads.append(t.loc[q > 0.8, "ret"].mean() - t.loc[q <= 0.2, "ret"].mean())
    s = np.asarray(spreads)
    return {"rows": int(keep.sum()), "share": float(keep.mean()), "acc": acc, "ic": ic,
            "gross_bp": float(s.mean() * 1e4), "net_bp": float((s.mean() - 4 * COST) * 1e4)}


def main() -> None:
    res = {}
    for p in sorted(Path(sys.argv[1]).glob("P_fold*_seed*.parquet")):
        d = pd.read_parquet(p)
        res[p.stem] = {st: {name: _read(part, keep) for name, keep in _filters(part).items()}
                       for st, part in ((st, d[d["stage"] == st].reset_index(drop=True)) for st in ("val", "test"))}
        print(p.stem, json.dumps({st: {n: round(v["acc"], 4) for n, v in r.items()} for st, r in res[p.stem].items()}),
              flush=True)
    Path(sys.argv[2]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
