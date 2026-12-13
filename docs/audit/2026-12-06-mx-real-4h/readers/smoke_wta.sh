#!/bin/bash
# 2026-12-11, T4. Smoke of the WTA decision experts (model/modular/wta.py): the adopted Y365 recipe plus preset wta4 or
# wtan4, one fold, one seed, one epoch, 20k rows: does it train, write its tables, and do the readers load them?
# Counted for nothing (no book is judged). Usage: smoke_wta.sh wta4|wtan4  (from a worktree at the WTA commit)
source /content/nig_env.sh
P=${1:-wtan4}
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
O=/content/wta_smoke/$P
mkdir -p $O /content/cfg
python3 - "$R/docs/jobs/modular-rolling-y365d-001.json" /content/cfg/smoke-$P.json $P $O <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["train"]["epochs"] = 1
c["artifact"] = "/content/art/y365_23_path5"
c["max_rows"] = 20000
c["workers"] = 1
c["rolling"]["max_folds"] = 1
c["rolling"]["seeds"] = [0]
c["model_overrides"]["preset"] = c["model_overrides"]["preset"] + [sys.argv[3]]
c["run_dir"] = sys.argv[4] + "/train"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/smoke-$P.json --out $O/out \
  --max-minutes 30 > $O/train.log 2>&1
echo "train exit $?" >> $O/train.log
cd $R/docs/audit/2026-12-06-mx-real-4h/readers && python - $O/out >> $O/train.log 2>&1 <<'PY'
import glob, sys
from books_r11 import margin
from read_r5 import load
d = sorted(glob.glob(f"{sys.argv[1]}/fold_*_seed_*"))[0]
j = load(d)
import pandas as pd
t = pd.read_parquet(f"{d}/test_table.parquet")
print("columns", [c for c in t.columns if "decision" in c])
m = margin(j)
print("rows", len(j), "margin mean", float(m.mean()), "sd", float(m.std()))
PY
echo "smoke done" >> $O/train.log
