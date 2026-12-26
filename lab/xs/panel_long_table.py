"""Round LOSS080, part F: the folds of ``jobs.rolling`` in one small table for ``readers/panel5d.py``. ``python lab/xs/panel_long_table.py OUT.parquet DIR [DIR ...]`` (DIR holds fold_*_seed_*)."""
import sys
from pathlib import Path

import pandas as pd

rows = []
for d in sorted(p for r in sys.argv[2:] for p in Path(r).glob("fold_*_seed_*")):
    if not (d / "fold_row.json").exists():
        continue
    v = pd.read_parquet(d / "panel_frame_val.parquet", columns=["time", "mu"])
    t = pd.read_parquet(d / "panel_frame_test.parquet", columns=["time", "coin", "mu", "y_ret"])
    t["fold"], t["seed"], t["centre"] = int(d.name[5:8]), int(d.name[-1]), v.groupby("time")["mu"].mean().mean()
    rows.append(t.astype({"mu": "float32", "y_ret": "float32", "centre": "float32"}))
pd.concat(rows).astype({"coin": "category"}).to_parquet(sys.argv[1], index=False)
print(len(rows), "folds")
