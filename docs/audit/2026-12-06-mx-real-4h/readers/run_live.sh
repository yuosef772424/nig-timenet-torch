#!/bin/bash
# 2026-12-12 Round LIVE (PREREGISTERED.md "Round LIVE"): the deploy recipe (Y365 at window 32, 8 seeds stacked) on
# the one unread unsealed period, and the production fit.
#   live7wd   : WD config, fold 7 only (train to 2026-06-16, test 2026-06-18 .. +100D, before the 2026-10-01 seal)
#   live7full : FULL config (every train row), the same fold: a second 8-seed draw
#   prodwd    : WD config, one fold whose train window ends 2026-09-24 (every unsealed day), for the trading bot
# Artifact: y365_23_path5 (ends at the time seal). Stacked trainer (rolling.stack_seeds), 3 processes on the L4.
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_live
mkdir -p $L /content/cfg /content/art
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r /content/drive/MyDrive/crypto_model/torch_artifacts/y365_23_path5 /content/art/
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
train() {  # train ARM SOURCE_JOB
  local j=modular-rolling-y365$1-001
  python3 - "$R/docs/jobs/modular-rolling-y365$2-001.json" /content/cfg/$j.json $1 $j <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
arm, job = sys.argv[3], sys.argv[4]
c["train"]["compile"] = None
c["device"], c["workers"] = "cuda", 1
r = c["rolling"]
r["stack_seeds"] = True
if arm.startswith("live7"):
    r.update(fold_ids=[7], max_folds=None, test_span="100D")
else:                                   # production: one fold, train window to 2026-09-24
    r.update(train_span="2455D", test_span="3D", max_folds=1)
c["run_dir"] = f"/content/drive/MyDrive/crypto/nig_timenet_runs/{job}/train"
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$j.json --out $D/$j/out \
    --max-minutes 600 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
log "round live train start"
train live7wd wd & train live7full full & train prodwd wd & wait
log "round live train all done"
