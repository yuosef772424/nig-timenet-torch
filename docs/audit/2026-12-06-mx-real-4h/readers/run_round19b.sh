#!/bin/bash
# 2026-12-08 evening, T4, next to Y365ws8 (run_round19.sh). Round 19b: Y365s8b (seeds 2 / 3), eager, artifact on local
# disk, then read_night.sh s8b and s8x4 (Y365s8 + Y365s8b, four seeds). Usage: run_round19b.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_round19
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r /content/drive/MyDrive/crypto_model/torch_artifacts/y365_23_path5 /content/art/
python3 - "$R/docs/jobs/modular-rolling-y365s8b-001.json" /content/cfg/y365s8b-001.json /content/art/y365_23_path5 <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/y365s8b-001.json \
  --out $D/modular-rolling-y365s8b-001/out --max-minutes 900 > $L/y365s8b-001_train.log 2>&1
log "y365s8b-001 train exit $?"
bash $A/read_night.sh s8b $D/modular-rolling-y365s8b-001/out
bash $A/read_night.sh s8x4 $D/modular-rolling-y365s8-001/out $D/modular-rolling-y365s8b-001/out
