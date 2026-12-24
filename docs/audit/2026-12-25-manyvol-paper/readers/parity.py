"""Known answer of the paper runner of ``many_vol``: 2026Q2 on the open coins, read in Round ARCH3, must come back.
``python parity.py ROOT JUDGED_FOLDER FULL.npz``: FULL is what ``arch_freeze.py`` wrote (weights and scores)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_paper as Q  # noqa: E402
import xs_book as B  # noqa: E402
import xs_run as R  # noqa: E402


def main() -> None:
    root, judged, full = sys.argv[1:]
    f = np.load(full)
    m, uni, names, x, _ = R.prepare(root, Path("."))               # the open coins, days before 2026-07-01
    te = np.flatnonzero((uni.index >= "2026-04-01") & (uni.index <= "2026-06-30"))
    ranks = Q.signal(m, uni, x, names, te)
    book = {}
    for name, s in (("judged", [np.load(Path(judged) / f"many_vol_s{k}" / "2026Q2.npy") for k in Q.SEEDS]),
                    ("frozen training", [f[f"score{k}"] for k in Q.SEEDS])):
        r = [pd.DataFrame(v, uni.index[te], uni.columns).rank(axis=1, pct=True) for v in s]
        now = [p.iloc[te] for p in ranks]
        print(f"runner against {name}: different cells",
              [int((a.notna() != b.notna()).sum().sum()) for a, b in zip(now, r, strict=True)], "largest rank change",
              [round(float((a - b).abs().max().max()), 5) for a, b in zip(now, r, strict=True)], "correlation",
              [round(float(a.stack().corr(b.stack())), 6) for a, b in zip(now, r, strict=True)])
        book[name] = sum(r) / len(r)
    book["runner"] = sum(p.iloc[te] for p in ranks) / len(ranks)
    for n, s in book.items():
        p = B.pnl(B.weights(s.reindex(uni.index), m, uni), m)["net"].loc["2026-04-01":]
        print(f"{n}: net of 2026Q2 {p.sum() * 100:+.2f} %")


if __name__ == "__main__":
    main()
