#!/bin/bash
# 2026-12-10, T4. Round XE (PREREGISTERED.md "Round XE", owner: add the experts to our model): Y365s8 plus three
# volatility-assigned experts read by every tower; XEs8 (seeds 0 / 1) and XEs8b (seeds 2 / 3) side by side, then
# read_night.sh xex4, c1d_sides.py and e5_rank.py. Usage: run_roundxe.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
# this checkout's code, not /content/nig-timenet-torch's (another session's branch can be checked out there)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundxe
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
cfg y365xes8-001; cfg y365xes8b-001
train y365xes8-001 &
train y365xes8b-001 &
wait
bash $A/read_night.sh xex4 $D/modular-rolling-y365xes8-001/out $D/modular-rolling-y365xes8b-001/out
OMP_NUM_THREADS=1 python -W ignore $A/c1d_sides.py $D/modular-rolling-y365xes8-001/out $D/modular-rolling-y365xes8b-001/out > $L/c1d_xex4.txt 2>&1
OMP_NUM_THREADS=1 python -W ignore $A/e5_rank.py $D/modular-rolling-y365xes8-001/out $D/modular-rolling-y365xes8b-001/out > $L/e5rank_xex4.txt 2>&1
log "round xe all done"
