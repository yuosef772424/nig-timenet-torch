#!/bin/bash
# 2026-12-12, L4. Round SLOT1K (PREREGISTERED.md "Round SLOT1K", owner): Y365 + slot encoding at 1000 TRAIN-quantile
# bins, seeds 0-2, 7 folds, one process (about 19.5 GB of the L4 at batch 512, so no second process). Read: gru7.py
# against Y365 and against SLOT-8 on seeds 0 / 1 (a symlink view), read_night.sh on seeds 0 / 1 (the rule) and on
# all three seeds (printed).
# Usage: [WORKERS=3] run_slot1k.sh [JOB_ID TAG]  (in the background; default the 1000-bin arm; Round SLOT1K amendment: modular-rolling-y365slot1klr-001 slot1klr)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
J=${1:-modular-rolling-y365slot1k-001}; TAG=${2:-slot1k}
L=$D/logs_$TAG
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "$TAG start"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
python3 - "$R/docs/jobs/$J.json" /content/cfg/$J.json <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"], c["device"], c["workers"] = None, "cuda", int(os.environ.get("WORKERS", 1))
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling \
  --config /content/cfg/$J.json --out $D/$J/out --max-minutes 600 > $L/train.log 2>&1
log "train exit $?"
V=/content/v_${TAG}01; rm -rf $V; mkdir -p $V
for d in $D/$J/out/fold_*_seed_0 $D/$J/out/fold_*_seed_1; do ln -s "$d" $V/; done
(cd $A && python -W ignore gru7.py $D/modular-rolling-y365-001/out $V > $L/vs_y365.txt 2>&1)
(cd $A && python -W ignore gru7.py $D/modular-rolling-y365slot-001/out $V > $L/vs_slot8.txt 2>&1)
bash $A/read_night.sh ${TAG}01 $V
bash $A/read_night.sh ${TAG}3 $D/$J/out
grep -h "flat_bins" $D/$J/train/*/*.json $L/train.log 2>/dev/null | head -3 > $L/flat_bins.txt
log "$TAG all read"
