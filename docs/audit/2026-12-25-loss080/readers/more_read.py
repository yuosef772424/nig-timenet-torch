"""Round LOSS080, part A (../PREREGISTERED.md): MASTER or MANY at the first epoch whose training loss is under each stop.
``python -W ignore docs/audit/2026-12-25-loss080/readers/more_read.py CACHE.pkl RUNS master|many CONTROL_DIR`` from the repository
root. RUNS: xs_more.py's OUT. The book is XS1's, net in % a day of capital; one side as in BADDAYS, % a trade."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = ["lab/xs", "docs/audit/2026-12-25-bad-days/readers"]
import bad_read as Q  # noqa: E402
import xs_book as B  # noqa: E402
import xs_run as R  # noqa: E402

STOPS = (0.95, 0.90, 0.85, 0.80)


def at_stop(root: Path, kind: str, stop: float, uni: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """The mean of the seeds' daily ranks at the first scored epoch at or under ``stop`` (else the last), and by fold its epoch."""
    ranks, took = [], {}
    for s in sorted(root.glob(f"{kind}_s*")):
        z = pd.DataFrame(np.nan, uni.index, uni.columns)
        for q, _, _, te in R.folds(uni.index):
            log = s / str(q) / "log.jsonl"
            rows = [json.loads(v) for v in log.read_text().splitlines()] if log.exists() else []
            if not rows or not (rows[-1]["done"] or rows[-1]["train"] <= stop):
                continue
            e = next((r["epoch"] for r in rows if r["train"] <= stop), rows[-1]["epoch"])
            took[s.name, str(q)] = e, rows[e - 1]["train"]
            z.iloc[np.flatnonzero(te)] = np.load(log.parent / f"e{e:03d}.npz")["test"].astype(np.float64)
        ranks.append(z.where(uni).rank(axis=1, pct=True))
    n = sum(r.notna().astype(int) for r in ranks)
    return sum(r.fillna(0) for r in ranks) / n.where(n > 0), took


def ci95(x: np.ndarray, block: int = 5, draws: int = 4000) -> tuple[float, float]:
    rng, n = np.random.default_rng(0), len(x)
    i = (rng.integers(0, n - block + 1, (draws, n // block + 1))[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return tuple(np.quantile(x[i].mean(axis=1), [0.025, 0.975]))


def main() -> None:
    c, root, kind = pd.read_pickle(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    m, uni, days = c["m"], c["uni"], c["buy"].index
    gain = {"buy": 100 * c["buy"], "sell": 100 * c["sell"]}
    ok, risk = gain["buy"].notna() & gain["sell"].notna(), c["risk"].loc[days]
    y = m["px"].shift(-Q.H) / m["px"] - 1
    vol = np.log(m["c"]).diff().rolling(60, min_periods=40).std().where(uni)
    sigs = {"recorded": Q.scores(sys.argv[4], uni)[0]}
    for k in STOPS:
        sigs[f"{k:.2f}"], took = at_stop(root, kind, k, uni)
        e = [v[0] for v in took.values()]
        print(f"stop {k:.2f}: folds {len(e)}, epochs {min(e)} to {max(e)}, mean {np.mean(e):.0f}; above the stop at the limit: "
              f"{[' '.join(f) for f, v in took.items() if v[1] > k]}")
    have = pd.concat([s.notna().any(axis=1) for s in sigs.values()], axis=1).all(axis=1)
    use = have.index[have]
    # the same days for all; a missing quarter is left out of every one
    net = {k: 100 * B.pnl(B.weights(s.where(have, np.nan), m, uni), m)["net"].reindex(use).dropna() for k, s in sigs.items()}
    control, rows = ("0.95" if kind == "master" else "recorded"), {}
    for k, s in sigs.items():
        x, d = net[k], net[k] - net[control]
        rows[k] = {"net": x.mean(), **{h: x.loc[v].mean() for h, v in Q.HALVES.items()}, "Sharpe": x.mean() / x.std() * 365**0.5,
                   "max DD": (x.cumsum().cummax() - x.cumsum()).max(), "less control": d.mean(), "lo": ci95(d.to_numpy())[0], "hi": ci95(d.to_numpy())[1],
                   "rank IC": B.rank_ic(s.where(have, np.nan), y.where(uni)).loc[use].mean(), "corr. vol": s.loc[use].corrwith(vol.loc[use], axis=1, method="spearman").mean()}
    t = pd.DataFrame(rows).T
    print(f"\n{kind}: {len(use)} days; control {control}\n" + t.round(3).to_string())
    a, b = t.loc["0.80"], t.loc[control]
    print("0.80:", "BETTER" if a["lo"] > 0 and all(a[h] > b[h] for h in Q.HALVES) else "WORSE" if a["hi"] < 0 else "NO DIFFERENCE SHOWN",
          "| futility look:", "STOP" if a["less control"] < -0.02 else "go on")
    rows = {}
    for k, s in sigs.items():
        on = have.reindex(days)
        for side, p in zip(("buy", "sell"), Q.picks(s.loc[days], ok, risk, 10), strict=True):
            x = gain[side].where(p).mean(axis=1)[on].dropna()
            share, longest = Q.in_runs(x)
            rows[side, k] = {"net a trade": x.mean(), "days lost %": 100 * (x < 0).mean(), "in runs of 5+ %": share, "longest": longest, "worst run": Q.runs(x)["sum"].min()}
    print("\none side, 10 % of the coins\n" + pd.DataFrame(rows).T.sort_index(level=0, sort_remaining=False).round(2).to_string())


if __name__ == "__main__":
    main()
