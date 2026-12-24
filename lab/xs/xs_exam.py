"""The exam of Round MASTERENS (docs/audit/2026-12-22-masterens/PREREGISTERED.md, amendment 1): the frozen weights of
seeds 2 to 5 on (a) the sealed coins, 2022-07 .. 2026-06, 20 % a side, and (b) the unsealed coins from 2026-07-01 on,
10 % a side. One reading: it refuses to run when RESULT exists.

``python lab/xs/xs_exam.py ROOT RUNS RESULT``   ROOT holds the sealed coins too (``xs_fetch.py ROOT --sealed``)
``... --check``: ROOT without sealed coins; the saved scores must come back from the saved weights
``... --pretend 0``: ROOT without sealed coins; 183 random ones play the sealed ones and no day after 2026-06-30 is read
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_fetch  # noqa: E402
import xs_master as M  # noqa: E402
import xs_official  # noqa: E402
import xs_run as R  # noqa: E402

LAST = pd.Period("2026Q2", "Q")
FOUR = slice(R.EARLY[0], R.JUDGED[1])


def scale(x: np.ndarray, train: np.ndarray, free: np.ndarray, days: np.ndarray) -> np.ndarray:
    """``xs_run.robust_z`` fitted on the training days of the UNSEALED coins, applied to ``days`` of every coin."""
    s = x[train][::7][:, free].reshape(-1, x.shape[2])
    s = s[np.isfinite(s).any(axis=1)]
    med = np.nanmedian(s, axis=0)
    mad = np.nanmedian(np.abs(s - med), axis=0) * 1.4826 + 1e-12
    return np.nan_to_num(np.clip((x[days] - med) / mad, -3, 3)).astype(np.float32)


def scores(x: np.ndarray, u: np.ndarray, free: np.ndarray, index: pd.DatetimeIndex, runs: Path, seed: int,
           dev: str) -> np.ndarray:
    from master import MASTER
    out, folds = np.full(u.shape, np.nan, np.float32), list(R.folds(index))
    train = {q: tr for q, tr, _, _ in folds}
    for q, _, _, te in folds:
        w = min(q, LAST)                                           # later days: the last frozen weights
        span = "early" if w < pd.Period(R.JUDGED[0], "Q") else "judged"
        net = MASTER(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                     gate_input_start_index=158, gate_input_end_index=221, beta=5).to(dev)
        net.load_state_dict(torch.load(runs / span / f"master_s{seed}" / f"{w}.pt", map_location=dev))
        net.eval()
        d = np.flatnonzero(te)
        first = d[0] - M.BACK + 1
        z = torch.from_numpy(scale(x, train[w], free, np.arange(first, d[-1] + 1))).to(dev)
        with torch.no_grad():
            for k in d:
                c = np.flatnonzero(u[k])
                if len(c) >= 20:
                    out[k, c] = net(z[k - first - M.BACK + 1:k - first + 1][:, c].transpose(0, 1)).cpu().numpy()
    return out


def book(sig: pd.DataFrame, m: dict, uni: pd.DataFrame, share: float, span: slice, cost: float = B.COST) -> pd.Series:
    return B.pnl(B.weights(sig, m, uni, share), m, cost)["net"].loc[span]


def verdict(a: dict, b: dict) -> str:
    if a["net"] <= 0:
        return "FAIL"
    return "PASS" if a["lo"] > 0 and b["net"] > 0 else "UNDECIDED"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("runs", type=Path)
    ap.add_argument("result", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--pretend", type=int, default=-1)
    a = ap.parse_args()
    real = not a.check and a.pretend < 0
    if real and a.result.exists():
        raise SystemExit(f"the exam was read once: {a.result}")
    xs_official.fetch("master", a.root)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m, uni, _, x, _ = R.prepare(a.root, Path("."), holdout=real)
    sealed = set(json.loads(xs_fetch.HOLDOUT.read_text())["sealed"])
    shut = np.array([c in sealed for c in uni.columns])
    if real != bool(shut.any()):
        raise SystemExit(f"{shut.sum()} sealed coins in {a.root}: wrong ROOT for this mode")
    if a.pretend >= 0:
        shut[np.random.default_rng(a.pretend).choice(len(shut), len(sealed), replace=False)] = True
    free = ~shut
    mk = M.market({k: v.loc[:, free] for k, v in m.items()}, uni.loc[:, free])     # the market columns of the training
    x = np.concatenate([x, np.repeat(mk[:, None].astype(np.float32), x.shape[1], 1)], axis=2)
    x[~np.isfinite(x)] = np.nan
    u, index = uni.to_numpy(), uni.index
    if a.check:
        for s in E.SEEDS:
            got, q = scores(x, u, free, index, a.runs, s, dev), index.to_period("Q")
            for span in ("early", "judged"):
                for p in sorted((a.runs / span / f"master_s{s}").glob("*.npy")):
                    old, new = np.load(p), got[q == pd.Period(p.stem, "Q")]
                    k = np.isfinite(old)
                    same = bool((k == np.isfinite(new)).all())
                    print(s, p.stem, "same coins", same, "largest difference", float(np.abs(old[k] - new[k]).max()),
                          "rank correlation", round(pd.Series(old[k]).corr(pd.Series(new[k]), method="spearman"), 6))
        return
    one = [pd.DataFrame(scores(x, u, free, index, a.runs, s, dev), index, uni.columns) for s in E.SEEDS]
    ranks = [o.where(uni).rank(axis=1, pct=True) for o in one]
    sig, new = E.mean_rank(ranks), slice(X.HOLDOUT, None)
    in_a, in_b = uni & shut, uni & free
    n_a = book(sig, m, in_a, 0.20, FOUR)
    rows = {"(a) sealed coins, four years": E.line(n_a), "(a) 2022-24": E.line(n_a.loc[slice(*R.EARLY)]),
            "(a) 2024-26": E.line(n_a.loc[slice(*R.JUDGED)]),
            "(a) at 0.15 %": E.line(book(sig, m, in_a, 0.20, FOUR, 0.0015)),
            "(a) at 10 % a side": E.line(book(sig, m, in_a, 0.10, FOUR))}
    if real:
        n_b = book(sig, m, in_b, 0.10, new)
        rows["(b) unsealed coins, new days"] = E.line(n_b)
    for s, r in zip(E.SEEDS, ranks, strict=True):
        rows[f"(a) seed {s}"] = E.line(book(r, m, in_a, 0.20, FOUR))
        if real:
            rows[f"(b) seed {s}"] = E.line(book(r, m, in_b, 0.10, new))
    for k, r in R.rules(m).items():
        rows[f"(a) {k}"] = E.line(book(r, m, in_a, 0.20, FOUR))
        if real:
            rows[f"(b) {k}"] = E.line(book(r, m, in_b, 0.10, new))
    text = [f"sealed coins {shut.sum()}, a day {in_a.loc[FOUR].sum(axis=1).mean():.1f}; days {index[0].date()} .. "
            f"{index[-1].date()}", pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"),
            "(a) by quarter, %: " + str({str(q): round(v * 100, 1) for q, v in
                                        n_a.groupby(n_a.index.to_period("Q")).sum().items()})]
    if real:
        text += ["(b) by month, %: " + str({str(q): round(v * 100, 1) for q, v in
                                           n_b.groupby(n_b.index.to_period("M")).sum().items()}) + f"; {len(n_b)} days",
                 "VERDICT: " + verdict(rows["(a) sealed coins, four years"], rows["(b) unsealed coins, new days"])]
        a.result.write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n".join(text), flush=True)


if __name__ == "__main__":
    main()
