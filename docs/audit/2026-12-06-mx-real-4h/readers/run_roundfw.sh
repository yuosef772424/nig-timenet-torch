#!/bin/bash
# 2026-12-11, the second TPU VM (24 cores, 47 GB; CPU, one thread a worker). Round FULL / WD (PREREGISTERED.md):
# FULL (max_rows lifted) and WD (weight decay 1e-2), 8 seeds each, trained side by side (8 workers each), then read as
# 8-seed ensembles with read_night.sh, hedged with beta_hedge.py beside the reference e8, and dsr.py.
source /content/nig_env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_roundfw
mkdir -p $L /content/cfg /content/art
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r /content/drive/MyDrive/crypto_model/torch_artifacts/y365_23_path5 /content/art/
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round fw start"
train() {  # train ARM
  local j=modular-rolling-y365$1-001
  python3 - "$R/docs/jobs/$j.json" /content/cfg/$j.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["device"] = "cpu"
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$j.json --out $D/$j/out \
    --max-minutes 1200 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
train full & train wd & wait
cd $A
for a in full wd; do
  bash $A/read_night.sh $a $D/modular-rolling-y365$a-001/out
  log "$a read"
done
python -W ignore beta_hedge.py $D/logs_night $D/modular-rolling-y365-001/out se_e8 full wd > $L/hedged.txt 2>&1
python -W ignore dsr.py $D/logs_night se_e8 full wd > $L/dsr.txt 2>&1
log "round fw all read"
