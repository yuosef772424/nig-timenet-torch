#!/bin/bash
# 2026-12-11, T4. Round ADD (PREREGISTERED.md "Round ADD", owner: add std, and std + rms, beside the data): Y365 with
# stem.input_extra [window_std] then [window_std, window_rms], seeds 0-2 on folds 0, 4, 6 (rolling.fold_ids), one
# rolling process at a time (WORKERS 1 on a 12 GB runtime beside other jobs); then each arm is read against Y365
# seeds 0 / 1 + Y365b seed 2 on the same folds (gru7.py, read_night.sh).
# Usage: [ARMS="addstd addstdrms"] [LOGS=dir] [READ_REF=1] [WAIT_PID=pid] run_roundadd.sh  (in the background; from a
# checkout that has stem.input_extra). Split over two runtimes (2026-12-11 20:30): each runs its own ARMS with its own
# LOGS folder (two runtimes must not append to one Drive file), READ_REF=1 on one of them only; WAIT_PID waits for a
# training process left running by an earlier runner of the same arm (its finished folds are then re-read).
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=${LOGS:-$D/logs_roundadd}
G=/content/add_ref
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round add start"
if [ -n "$WAIT_PID" ]; then while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done; log "pid $WAIT_PID done"; fi
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
ARMS=${ARMS:-addstd addstdrms}
for a in $ARMS; do
  J=modular-rolling-y365$a-001
  python3 - "$R/docs/jobs/$J.json" /content/cfg/$J.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"], c["device"], c["workers"] = None, "cuda", 1
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$J.json \
    --out $D/$J/out --max-minutes 900 > $L/${a}_train.log 2>&1
  log "$a train exit $?"
done
rm -rf $G; mkdir -p $G
for f in 000 004 006; do
  for s in 0 1; do ln -s $D/modular-rolling-y365-001/out/fold_${f}_seed_$s $G/; done
  ln -s $D/modular-rolling-y365b-001/out/fold_${f}_seed_2 $G/
done
[ "${READ_REF:-1}" = 1 ] && bash $A/read_night.sh add_ref $G
cd $A
for a in $ARMS; do
  python -W ignore gru7.py $G $D/modular-rolling-y365$a-001/out > $L/${a}_vs_ref.txt 2>&1
  bash $A/read_night.sh $a $D/modular-rolling-y365$a-001/out
  log "$a read"
done
log "round add all read"
