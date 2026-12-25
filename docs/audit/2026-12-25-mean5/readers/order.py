"""Round MEAN5: which move does each arm order best? The rank IC with the move after 1 to 5 days and with the mean of
the five. ``python order.py ROOT NAME=FOLDER:ARM:SEEDS ...``."""
import sys
from pathlib import Path

import pandas as pd

sys.path[:0] = [str(Path(__file__).parents[4] / "lab" / k) for k in ("arch", "xs")]
import arch_read as A  # noqa: E402
import xs_book as B  # noqa: E402
import xs_ens as E  # noqa: E402


def main() -> None:
    root, *arms = sys.argv[1:]
    m, uni, _ = A.daily(root)
    path = [(m["px"].shift(-k) / m["px"] - 1).where(uni) for k in range(1, 6)]
    known = path[-1].notna()
    to = {f"day {k}": p.where(known) for k, p in enumerate(path, 1)} | {"mean": sum(path) / 5}
    rows = {}
    for a in arms:
        name, spec = a.split("=")
        folder, arm, ids = spec.rsplit(":", 2)
        s = E.mean_rank([A.scores(Path(folder), arm, int(i), uni, "ALL") for i in ids.split(",")])
        for span in ("E", "J"):
            k = slice(*A.SPAN[span])
            rows[f"{name} {span}"] = {n: B.rank_ic(s, y).loc[k].mean() for n, y in to.items()}
    print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
