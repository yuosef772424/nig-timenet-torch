#!/bin/bash
# 2026-12-11, T4. Round GRU0 (PREREGISTERED.md "Round GRU0", owner: "retrain fold 0 with a GRU, I think the
# transformer is unstable"): the e8 recipe with trunk.kind gru on fold 0, 8 seeds trained solo (each its own batch
# order), then gru0.py against e8's fold 0 (Round SE's seeds 0-7, transformer).
# Usage: [WORKERS=1] run_roundgru0.sh  (in the background; from a checkout that has gru0.py)
# WORKERS stays 1 on a 12 GB runtime: jobs.rolling gives every seed at least one process (worker_shares), so any
# WORKERS > 1 with 8 seeds starts 8 processes of about 1.9 GB (2026-12-11: that killed Round WTA's training by OOM).
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundgru0
J=modular-rolling-y365gru0-001
mkdir -p $L /content/cfg /content/art /content/gru0
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round gru0 start"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
python3 - "$R/docs/jobs/$J.json" /content/cfg/$J.json "${WORKERS:-1}" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = "/content/art/y365_23_path5"
c["workers"] = int(sys.argv[3])
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$J.json \
  --out $D/$J/out --max-minutes 900 > $L/train.log 2>&1
log "gru0 train exit $?"
out() { case $1 in 0|1) echo $D/modular-rolling-y365-001/out;; 2|3) echo $D/modular-rolling-y365b-001/out;;
  4|5) echo $D/modular-rolling-y365c-001/out;; 6|7) echo $D/modular-rolling-y365d-001/out;; esac; }
rm -rf /content/gru0/e8; mkdir -p /content/gru0/e8
for s in 0 1 2 3 4 5 6 7; do ln -s $(out $s)/fold_000_seed_$s /content/gru0/e8/; done
cd $A
python -W ignore gru0.py /content/gru0/e8 $D/$J/out > $L/gru0.txt 2>&1
log "round gru0 all read"
