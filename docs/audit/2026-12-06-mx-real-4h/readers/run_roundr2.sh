#!/bin/bash
# 2026-12-09, T4. Round R2 (PREREGISTERED.md "Round R2"): R1 with the decision payoff centred on the timestamp
# median; R2s8 (seeds 0 / 1) and R2s8b (seeds 2 / 3) side by side, eager, artifact y365_23_path5 on local disk, then
# read_night.sh r2x4 and c1d_sides.py. Usage: run_roundr2.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
# this checkout's code, not /content/nig-timenet-torch's (another session's branch can be checked out there)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundr2
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
cd $A
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
cfg() {
  python3 - "$R/docs/jobs/modular-rolling-$1.json" "/content/cfg/$1.json" /content/art/y365_23_path5 <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
}
train() {
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$1.json \
    --out $D/modular-rolling-$1/out --max-minutes 900 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
cfg y365r2s8-001; cfg y365r2s8b-001
train y365r2s8-001 &
train y365r2s8b-001 &
wait
bash $A/read_night.sh r2x4 $D/modular-rolling-y365r2s8-001/out $D/modular-rolling-y365r2s8b-001/out
OMP_NUM_THREADS=1 python -W ignore $A/c1d_sides.py $D/modular-rolling-y365r2s8-001/out $D/modular-rolling-y365r2s8b-001/out > $L/c1d_r2x4.txt 2>&1
log "round r2 all done"
