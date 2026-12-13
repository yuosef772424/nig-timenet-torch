#!/bin/bash
# 2026-12-10, T4. Round SE (PREREGISTERED.md "Round SE", owner: the seed ensemble first, back to window 32):
# read the six existing window-32 seeds now; after Round W128's last read, train Y365d (seeds 6 / 7, window 32) and read the window-32 seed groups with
# read_night.sh: singles, disjoint pairs, disjoint quads and all eight. A group is a local folder of symlinks to its
# seeds' fold folders (runs.runs_and_folds globs fold_*_seed_*), so no reader changes.
# Usage: [READ_ONLY=1] run_roundse.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundse
mkdir -p $L /content/cfg /content/art /content/se
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round se start"
[ -n "$READ_ONLY" ] || [ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
python3 - "$R/docs/jobs/modular-rolling-y365d-001.json" /content/cfg/y365d-001.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
out() { case $1 in 0|1) echo $D/modular-rolling-y365-001/out;; 2|3) echo $D/modular-rolling-y365b-001/out;;
  4|5) echo $D/modular-rolling-y365c-001/out;; 6|7) echo $D/modular-rolling-y365d-001/out;; esac; }
group() {  # group NAME SEED...
  local g=$1; shift; rm -rf /content/se/$g; mkdir -p /content/se/$g
  for s in "$@"; do ln -s $(out $s)/fold_*_seed_$s /content/se/$g/; done
  bash $A/read_night.sh se_$g /content/se/$g
}
cd $A
# the six existing seeds are read at once (CPU); Y365d trains only after Round W128's last read (one GPU job at a time)
if ! grep -q 'round se six seeds read' $L/done.txt; then   # a READ_ONLY run may have read them already
  for s in 0 1 2 3 4 5; do group s$s $s; done
  group p01 0 1; group p23 2 3; group p45 4 5; group q0123 0 1 2 3
  log "round se six seeds read"
fi
[ -n "$READ_ONLY" ] && exit 0   # READ_ONLY=1: a CPU runtime reads the six seeds and stops (no training)
# NO_W128_WAIT=1: do not wait for Round W128 (its L128 seed 0 moved to P3, docs/plans/2026-12-11-priorities.md)
[ -n "$NO_W128_WAIT" ] || until grep -q 'round w128 full read' $D/logs_roundw128/done.txt; do sleep 120; done
NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/y365d-001.json \
  --out $D/modular-rolling-y365d-001/out --max-minutes 1200 > $L/y365d-001_train.log 2>&1
log "y365d-001 train exit $?"
for s in 6 7; do group s$s $s; done
group p67 6 7; group q4567 4 5 6 7; group e8 0 1 2 3 4 5 6 7
log "round se all read"
