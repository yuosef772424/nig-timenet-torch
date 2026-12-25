"""Walk-forward of the TIMING-L arms: ``python lab/timing/tm_run.py ROOT ARM[,ARM] [shuffle|plant|recent]`` ->
ROOT/fc_<arm>.parquet. A refit every quarter on all earlier rows whose longest label ended before the quarter; the
checks refit once a year; ``recent`` (round 2) trains on the last two years only."""

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import tm_data as D
import tm_models as M

FIRST_TRAIN, FIRST_FC = pd.Timestamp("2020-04-01"), pd.Timestamp("2021-07-01")
GAP = max(D.HORIZONS)
_D: dict = {}


def arrays(d: dict, check: str = "") -> dict:
    x, y = d["x"], d["y"].to_numpy(float)
    ok = np.flatnonzero(np.isfinite(y).all(1) & (x.index >= FIRST_TRAIN) & (d["idx"][:, 9] >= 0))
    if check in ("shuffle", "plant"):
        rng = np.random.default_rng(7)  # whole 30-day blocks move, so the labels keep their overlap
        blocks = np.array_split(ok, len(ok) // 180)
        y0, y = y, y.copy()
        y[ok] = y0[np.concatenate([blocks[i] for i in rng.permutation(len(blocks))])]
    if check == "plant":
        g = (-x["mkt_r3"].clip(-3, 3) + 4 * x["up6"]).to_numpy()
        g = (g - np.nanmean(g[ok])) / np.nanstd(g[ok])
        y = 0.1 * np.nan_to_num(g)[:, None] + y * 0.99**0.5
    return {"x": x.to_numpy(float), "y": y, "seq": d["seq"], "idx": d["idx"], "t": x.index, "ok": ok}


def _init(path: str, check: str) -> None:
    with open(path, "rb") as fh:
        _D.update(arrays(pickle.load(fh), check))


def _fold(job: tuple) -> tuple[str, pd.DataFrame]:
    arm, start, end, recent = job
    t, ok = _D["t"], _D["ok"]
    first = t.searchsorted(start)
    tr = ok[ok < first - GAP]
    if recent:
        tr = tr[t[tr] >= start - pd.Timedelta(days=730)]
    te = np.flatnonzero((t >= start) & (t < end))
    fc = M.ARMS[arm](_D, tr, te, GAP)
    return arm, pd.DataFrame(fc, t[te], [str(h) for h in D.HORIZONS])


def main() -> None:
    root, arms, check = Path(sys.argv[1]), sys.argv[2].split(","), sys.argv[3] if len(sys.argv) > 3 else ""
    cuts = [*pd.date_range(FIRST_FC, D.HOLDOUT, freq="12MS" if check in ("shuffle", "plant") else "QS")]
    if cuts[-1] < D.HOLDOUT:
        cuts.append(D.HOLDOUT)
    jobs = [(a, s, e, check == "recent") for a in arms for s, e in zip(cuts[:-1], cuts[1:], strict=True)][
        ::-1
    ]  # the longest fits first
    start = time.time()
    with Pool(4, _init, (str(root / "timing.pkl"), check)) as p:
        got = p.map(_fold, jobs, chunksize=1)
    if check:
        _init(str(root / "timing.pkl"), check)
    for a in arms:
        fc = pd.concat([f for b, f in got if b == a]).sort_index()
        fc.to_parquet(root / f"fc_{a}{'_' + check if check else ''}.parquet")
        if check in ("shuffle", "plant"):  # the planted oracle scores 0.10 by construction
            y = pd.DataFrame(_D["y"], _D["t"], fc.columns).reindex(fc.index)
            print(check, a, "IC of the 2 / 3 / 6 bar forecast:", fc.corrwith(y).round(3).tolist())
    print(arms, check, f"{time.time() - start:.0f} s, {len(jobs)} fits; no score is printed here", flush=True)


if __name__ == "__main__":
    main()
