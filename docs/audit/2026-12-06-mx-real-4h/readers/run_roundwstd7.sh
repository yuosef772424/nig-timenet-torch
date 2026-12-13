#!/bin/bash
# 2026-12-11, T4. Round WSTD7 (PREREGISTERED.md "Round WSTD7", from ENC0): Y365 with stem.input_scaler window_std
# (no encoding), seeds 0 / 1, 7 folds, one rolling process (WORKERS 1 on a 12 GB runtime beside other jobs). Read with
# gru7.py (against Y365 on the same seeds and folds) and read_night.sh (the books).
# Usage: run_roundwstd7.sh  (in the background; from a checkout that has the window_std scaler)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundwstd7
J=modular-rolling-y365wstd-001
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round wstd7 start"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
python3 - "$R/docs/jobs/$J.json" /content/cfg/$J.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"], c["device"], c["workers"] = None, "cuda", 1
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$J.json \
  --out $D/$J/out --max-minutes 900 > $L/train.log 2>&1
log "wstd7 train exit $?"
(cd $A && python -W ignore gru7.py $D/modular-rolling-y365-001/out $D/$J/out > $L/wstd7_vs_y365.txt 2>&1)
bash $A/read_night.sh wstd7 $D/$J/out
log "round wstd7 all read"
