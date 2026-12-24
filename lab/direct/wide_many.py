"""Several losses of ``wide158.py`` side by side on a machine with little memory: the parent loads the data and scales
each quarter once, a forked child trains one net on it. The nets, seeds and files are those of ``wide158.py --last``.
``python lab/direct/wide_many.py ROOT OUT LOSSES SEED [--epochs 24] [--quarters 16] [--plant L]``; resumes."""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import wide158 as D  # noqa: E402

W, R, WAIT = D.W, D.R, 300                                        # seconds: a killed child cannot release its turn


def scaled(pan: D.Panel158, tr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(R.robust_z(pan.raw, tr))


def child(pan: D.Panel158, x: torch.Tensor, fold: tuple, loss: str, seed: int, epochs: int, out: Path,
          turn, over) -> None:
    pan.raw, pan.dev = None, "cuda" if torch.cuda.is_available() else "cpu"
    pan.x = x.to(pan.dev)
    q, tr, va, te = fold

    def change(trainer) -> None:                                   # the scalers are fitted: the memory peak is over
        D.xs_loss.USE[loss](trainer)
        torch.cuda.empty_cache()
        turn.release()
        over.release()
        mine.clear()

    mine = [turn.acquire(timeout=WAIT)]                            # one net at a time through the peak
    try:
        s, info = W.fit_net(pan, q, tr, va, te, 2, seed, epochs, out / f"{q}.pt", change, True)
    finally:
        if mine:                                                   # it broke before its turn was over
            turn.release()
            over.release()
    if pan.signal is not None:
        k = np.isfinite(s)
        info["planted_ic"] = W.day_ic(s[k], pan.signal[k], np.nonzero(k)[0])
    (out / f"{q}.json").write_text(json.dumps(info), encoding="utf-8")
    np.save(out / f"{q}.npy", s[te])
    info.pop("val_by_epoch")
    print(time.strftime("%T"), out.name, q, json.dumps(info), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("out", type=Path)
    ap.add_argument("losses")
    ap.add_argument("seed", type=int)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--quarters", type=int, default=16)
    ap.add_argument("--oldest", action="store_true", help="start at the oldest quarter (a second machine)")
    ap.add_argument("--middle", default="", choices=["", "up", "down"],
                    help="from the middle quarter up, or down to the oldest, then the rest (a third machine)")
    ap.add_argument("--only", default="", help="these quarters, in this order: 2024Q3,2024Q4")
    ap.add_argument("--plant", default="", choices=["", "L", "N"])
    ap.add_argument("--strength", type=float, default=0.2)
    a = ap.parse_args()
    fork, first = mp.get_context("fork"), pd.Period(R.JUDGED[0], "Q")   # the parent never touches the card
    pan = D.Panel158(a.root, "cpu", a.plant, a.strength)
    folds = sorted(R.folds(pan.index), key=lambda f: f[0], reverse=not a.oldest)[:a.quarters]
    if a.only:
        folds = [f for q in a.only.split(",") for f in folds if str(f[0]) == q]
    if a.middle:
        folds = sorted(folds, key=lambda f: f[0], reverse=a.middle == "down")
        folds = sorted(folds, key=lambda f: (f[0] >= first) != (a.middle == "up"))

    def upcoming():
        """The next quarter with missing nets and its scaled inputs; what another machine finished is not repeated."""
        for f in folds:
            jobs = []
            for loss in a.losses.split(","):
                out = a.out / ("early" if f[0] < first else "judged") / f"direct158{loss.replace('_', '')}_s{a.seed}"
                out.mkdir(parents=True, exist_ok=True)
                if not (out / f"{f[0]}.npy").exists():
                    jobs.append((f, loss, out))
            if jobs:
                yield jobs, scaled(pan, f[1])

    bad, line = 0, upcoming()
    now = next(line, None)
    while now is not None:
        jobs, x = now
        turn, over = fork.Semaphore(1), fork.Semaphore(0)
        runs = [fork.Process(target=child, args=(pan, x, f, loss, a.seed, a.epochs, out, turn, over))
                for f, loss, out in jobs]
        for r in runs:
            r.start()
        for _ in runs:
            over.acquire(timeout=WAIT)                             # the next quarter waits until the peaks are over
        del x, now
        now = next(line, None)
        for r in runs:
            r.join()
            bad += r.exitcode != 0
    if bad:
        raise SystemExit(f"{bad} trainings failed; start again to repeat them")


if __name__ == "__main__":
    main()
