#!/bin/bash
# 2026-12-10, T4. Round W128 (PREREGISTERED.md "Round W128", owner: window 128 at stride 1, logret_std and Y365):
# L128 and Y128 (seeds 0 / 1 each) side by side, then read_night.sh l128 / y128 / y365x2 and c1d_sides on each.
# The two artifacts are built on the CPU runtime from the feature store (readers/w128_cfg.py) and copied to Drive.
# Usage: run_roundw128.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
# this checkout's code, not /content/nig-timenet-torch's (another session's branch can be checked out there)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundw128
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
cd $A
for a in w128_logret_path5 w128_y365_path5; do
  [ -f /content/art/$a/manifest.json ] || cp -r $T/$a /content/art/
done
cfg() {
  python3 - "$R/docs/jobs/modular-rolling-$1.json" "/content/cfg/$1.json" /content/art/$2 <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
}
train() {
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$1.json \
    --out $D/modular-rolling-$1/out --max-minutes 1200 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
cfg l128-001 w128_logret_path5; cfg y128-001 w128_y365_path5
train l128-001 &
train y128-001 &
wait
bash $A/read_night.sh l128 $D/modular-rolling-l128-001/out
bash $A/read_night.sh y128 $D/modular-rolling-y128-001/out
bash $A/read_night.sh y365x2 $D/modular-rolling-y365-001/out
for t in l128 y128; do
  OMP_NUM_THREADS=1 python -W ignore $A/c1d_sides.py $D/modular-rolling-$t-001/out $D/modular-rolling-$t-001/out > $L/c1d_$t.txt 2>&1
done
log "round w128 all done"
