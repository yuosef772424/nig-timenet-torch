#!/bin/bash
# 2026-12-11, T4. Round GRU0, owner amendment 15:50 (PREREGISTERED.md "Round GRU0"): the GRU trunk on Y365's own
# seeds (0 / 1) and 7 folds (`modular-rolling-y365gru-001`), one rolling process (WORKERS stays 1 on a 12 GB runtime:
# jobs.rolling gives every seed at least one process), then gru7.py against Y365 (transformer, same seeds and folds).
# Usage: run_roundgru7.sh  (in the background; from a checkout that has gru7.py)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundgru7
J=modular-rolling-y365gru-001
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round gru7 start"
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
log "gru7 train exit $?"
cd $A
python -W ignore gru7.py $D/modular-rolling-y365-001/out $D/$J/out > $L/gru7.txt 2>&1
bash $A/read_night.sh gru7 $D/$J/out
log "round gru7 all read"
