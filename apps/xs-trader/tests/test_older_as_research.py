"""PANEL and IR on the phone against their forecasts recorded when they were tested (fold 6, days they had not seen). Prints gaps, never
a result. ``python tests/test_older_as_research.py ROOT TABLES MOMENT [MOMENT ...]`` from ``apps/xs-trader``: ROOT as ``lab/xs/xs_paper.py``
fills it; TABLES holds ``panel0_test.parquet`` and the like (``coin end_time mu``: a run's TEST table, model and seed in the name)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import older as O  # noqa: E402
from app.candles import BAR  # noqa: E402


def main() -> None:
    root, tables, net, bad = Path(sys.argv[1]), Path(sys.argv[2]), O.load(), 0
    rows = {c: pd.read_parquet(root / "raw4h" / f"{c}.parquet", columns=["t", "o", "h", "l", "c", "qv"]).to_numpy(float) for c in net[1]}
    seen = {f.name.split("_")[0]: pd.read_parquet(f, columns=["coin", "end_time", "mu"]) for f in sorted(tables.glob("*[01]_test.parquet"))}
    for t in map(pd.Timestamp, sys.argv[3:]):
        names, x = O.windows(rows, net[1], t.value // 10**6, BAR)
        for k, d in seen.items():
            want = d[d["end_time"] == t].set_index("coin")["mu"]
            got = pd.Series(O.forecast(x, net[0][k]), names)
            gap, order = (got - want).abs().max(), got.corr(want.reindex(got.index), method="spearman")
            bad += len(got) != len(want) or gap > 2e-4 or order < .999
            line = O.LINES[int(k[-1])] if k.startswith("panel") else None
            if line:
                a, b = set(got.index[got >= line]), set(want.index[want >= line])
                bad += len(a ^ b) > 1
                print(t, k, "bought by PANEL's own rule", len(a), "of", len(b), "different", len(a ^ b))
            print(t, k, "coins", len(got), "of", len(want), f"largest gap {gap:.1e} order {order:.4f}")
    raise SystemExit(bool(bad or not seen))


if __name__ == "__main__":
    main()
