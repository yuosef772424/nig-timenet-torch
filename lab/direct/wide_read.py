"""Round DIRECTW step 2 (docs/audit/2026-12-22-direct/PREREGISTERED_WIDE.md): the depth by VALIDATION rank IC, then the
book of Round XS1 for every arm and the ridge. ``python lab/direct/wide_read.py ROOT RUNS``."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "xs"))
import xs_book as B  # noqa: E402
import xs_data as X  # noqa: E402
import xs_read  # noqa: E402
import xs_run as R  # noqa: E402

DEPTHS, SEEDS = (0, 1, 2, 4), (0, 1, 2)


def signal(folder: Path, index: pd.DatetimeIndex, columns: pd.Index) -> pd.DataFrame:
    out, q = np.full((len(index), len(columns)), np.nan), index.to_period("Q")
    parts = sorted(folder.glob("*.npy"))
    assert len(parts) == 8, (folder, len(parts))
    for p in parts:
        out[q == pd.Period(p.stem, "Q")] = np.load(p)
    return pd.DataFrame(out, index, columns)


def main() -> None:
    runs, span = Path(sys.argv[2]), slice(*R.JUDGED)
    val = pd.DataFrame({(d, s): {p.stem: json.loads(p.read_text())["val_ic"] for p in
                                 (runs / f"D{d}_s{s}").glob("*.json")} for d in DEPTHS for s in SEEDS}).sort_index()
    v = val.T.groupby(level=0).mean()                              # depth x quarter, seeds averaged
    best = v.mean(axis=1).idxmax()
    limit = v.loc[best].mean() - v.loc[best].std() / v.shape[1] ** 0.5
    depth = int(v.index[v.mean(axis=1) >= limit].min())
    print("VALIDATION rank IC\n", v.assign(mean=v.mean(axis=1)).round(4).to_string())
    print(f"best {best}, limit {limit:.4f} -> CHOSEN DEPTH {depth}\n")
    m = X.load(sys.argv[1])
    uni = X.universe(m)
    y = X.label(m, uni)
    sig = {f"D{d}_s{s}": signal(runs / f"D{d}_s{s}", y.index, y.columns) for d in DEPTHS for s in SEEDS}
    sig |= {"RIDGE60": signal(runs / "RIDGE", y.index, y.columns), **R.rules(m)}
    fmt = {"float_format": lambda x: f"{x:.3f}"}
    print(pd.DataFrame({k: B.read(s, m, uni, y, *R.JUDGED) for k, s in sig.items()}).T.to_string(**fmt), flush=True)
    qv = m["qv"].rolling(30, min_periods=25).median().where(uni)
    liquid = uni & qv.ge(qv.median(axis=1), axis=0)
    ret = (m["px"].shift(-1) / m["px"] - 1).fillna(0.0)
    rows, quarters = {}, {}
    for k in [f"D{depth}_s{s}" for s in SEEDS] + ["RIDGE60"]:
        w = B.weights(sig[k], m, uni)
        p = B.pnl(w, m).loc[span]
        x = p["net"].sort_values()
        cut = int(len(x) * 0.05)
        coin = (w * ret - w * m["fund"]).loc[span].sum()
        rows[k] = {"cost 0.15 %": B.pnl(w, m, 0.0015).loc[span, "net"].mean() * 100,
                   "tail cut": x.iloc[cut:-cut].mean() * 100,
                   "liquid": B.pnl(B.weights(sig[k], m, liquid), m).loc[span, "net"].mean() * 100,
                   "top coin / sum": coin.abs().max() / abs(coin.sum()),
                   "long leg": (w.clip(lower=0) * ret).loc[span].sum(axis=1).mean() * 100,
                   "short leg": (w.clip(upper=0) * ret).loc[span].sum(axis=1).mean() * 100}
        quarters[k] = p["net"].groupby(p.index.to_period("Q")).sum() * 100
    print("\nCHOSEN DEPTH, audit\n" + pd.DataFrame(rows).T.to_string(**fmt))
    print("\nNET BY QUARTER (%)\n" + pd.DataFrame(quarters).T.to_string(**fmt))
    ranks = [sig[f"D{depth}_s{s}"].where(uni).loc[span].rank(axis=1, pct=True) for s in SEEDS]
    pairs = ((0, 1), (0, 2), (1, 2))
    print("\nseed agreement", [round(ranks[a].corrwith(ranks[b], axis=1).mean(), 2) for a, b in pairs])
    print("five-day return over the basket by decile (%), three seeds together\n"
          + xs_read.deciles(sum(ranks), y.loc[span]).to_string(**fmt))


if __name__ == "__main__":
    main()
