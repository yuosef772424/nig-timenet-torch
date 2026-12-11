#!/bin/bash
# 2026-12-11, T4. Round ENC (PREREGISTERED.md "Round ENC", owner: the input encoding, two seeds per fold): Y365 with
# stem.encode ple, then slot (8 bins, TRAIN quantiles), seeds 0 / 1, 7 folds, one rolling process at a time (WORKERS
# stays 1 on a 12 GB runtime beside other jobs: jobs.rolling gives every seed at least one process). Each arm is read
# with gru7.py (any arm against Y365 on the same seeds and folds) and read_night.sh (the books).
# Usage: run_roundenc.sh  (in the background; from a checkout that has stem.encode)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundenc
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round enc start"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
for a in ple slot; do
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
  (cd $A && python -W ignore gru7.py $D/modular-rolling-y365-001/out $D/$J/out > $L/${a}_vs_y365.txt 2>&1)
  bash $A/read_night.sh enc_$a $D/$J/out
  log "$a read"
done
log "round enc all read"
