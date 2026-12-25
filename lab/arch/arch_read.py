"""Round ARCH, the reader: ``python lab/arch/arch_read.py ROOT E|J|ALL REF NAME=FOLDER:ARM:SEEDS ...`` prints each
arm's book by the rules of XS1 (mean of the seeds' daily ranks, and the mean of the single seeds) and its paired change
from REF by day, 5-day blocks, CI95. The daily data are cached beside the runs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_ens as E  # noqa: E402
import xs_jump as J  # noqa: E402
import xs_run as R  # noqa: E402

SPAN = {"E": R.EARLY, "J": R.JUDGED, "ALL": (R.EARLY[0], R.JUDGED[1])}


def daily(root: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    p = Path(root) / "arch" / "daily.pkl"
    if not p.exists():
        m = X.load(root)
        pd.to_pickle(m, p)
    m = pd.read_pickle(p)
    uni = X.universe(m)
    return m, uni, X.label(m, uni)


def raw(folder: Path, arm: str, seed: int, uni: pd.DataFrame, span: str) -> pd.DataFrame:
    """What one net gave over the quarters of ``span``; a missing quarter stops the reading."""
    s = pd.DataFrame(np.nan, uni.index, uni.columns, dtype=np.float32)
    for q in pd.period_range(*SPAN[span], freq="Q"):
        k = (s.index >= q.start_time) & (s.index <= q.end_time)
        part = "early" if q < pd.Period(R.JUDGED[0], "Q") else "judged"
        s.loc[k] = np.load(folder / part / f"{arm}_s{seed}" / f"{q}.npy")
    return s.where(uni)


def scores(folder: Path, arm: str, seed: int, uni: pd.DataFrame, span: str) -> pd.DataFrame:
    """The same as daily percentile ranks."""
    return raw(folder, arm, seed, uni, span).rank(axis=1, pct=True)


def main() -> None:
    root, span, ref, *arms = sys.argv[1:]
    m, uni, y = daily(root)
    k, net, rows = slice(*SPAN[span]), {}, {}
    ret = m["px"].shift(-1) / m["px"] - 1
    over = ret.sub(ret.where(uni).mean(axis=1), axis=0).fillna(0.0)
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        one = [scores(Path(folder), arm, int(s), uni, span) for s in ids.split(",")]
        ens = E.mean_rank(one)
        w = B.weights(ens, m, uni)
        net[name] = B.pnl(w, m)["net"].loc[k]
        alone = [B.pnl(B.weights(s, m, uni), m)["net"].loc[k].mean() * 100 for s in one] if len(one) > 1 else []
        rows[name] = {**E.line(net[name]), "ic": B.rank_ic(ens, y).loc[k].mean(),
                      "long": (w.clip(lower=0) * over).sum(axis=1).loc[k].mean() * 100,
                      "short": (w.clip(upper=0) * over).sum(axis=1).loc[k].mean() * 100,
                      "jump": J.jump_part(w, over).loc[k].mean(), "turn": w.diff().abs().sum(axis=1).loc[k].mean(),
                      "seeds": np.mean(alone) if alone else np.nan,
                      "least": min(alone, default=np.nan), "most": max(alone, default=np.nan)}
    for name in rows:
        d = (net[name] - net[ref]).to_numpy() * 100
        lo, hi = J.ci95(d) if name != ref else (0.0, 0.0)
        rows[name] |= {"less_ref": d.mean(), "d_lo": lo, "d_hi": hi,
                       "corr": np.corrcoef(net[name], net[ref])[0, 1]}
    print(span, SPAN[span], "change from", ref)
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
