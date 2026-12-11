#!/bin/bash
# 2026-12-11, T4. Round WTA (PREREGISTERED.md "Round WTA"): WTA (wta4) and WTAN (wtan4), 8 seeds each, trained side by
# side (2 workers each), then read as 8-seed ensembles with read_night.sh, hedged with beta_hedge.py, and the expert
# readings 1-3 with wta_read.py. The reference e8 (Round SE) is already read (logs_night/se_e8_*).
source /content/nig_env.sh
[ -n "$NIG_DEVICE" ] && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0  # CPU host: one thread a worker, no TPU backend (one process holds the TPU)
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_roundwta
mkdir -p $L /content/cfg /content/art
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r /content/drive/MyDrive/crypto_model/torch_artifacts/y365_23_path5 /content/art/
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round wta start"
train() {  # train ARM
  local j=modular-rolling-y365$1-001
  python3 - "$R/docs/jobs/$j.json" /content/cfg/$j.json <<'PY'
import json, os, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["device"] = os.environ.get("NIG_DEVICE", c["device"])   # cpu on the TPU VM (24 cores, 47 GB; 2026-12-11)
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$j.json --out $D/$j/out \
    --max-minutes 1200 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
if [ -n "$WAIT_TRAINED" ]; then   # the training runs elsewhere (per-seed jobs): wait for all 2 x 8 x 7 test tables
  until [ "$(ls $D/modular-rolling-y365{wta,wtan}-001/out/fold_*_seed_*/test_table.parquet 2>/dev/null | wc -l)" \
    -ge 112 ]; do sleep 120; done
else
  train wta & train wtan & wait
fi
cd $A
for a in wta wtan; do
  bash $A/read_night.sh $a $D/modular-rolling-y365$a-001/out
  python -W ignore wta_read.py $D/modular-rolling-y365$a-001/out > $L/${a}_experts.txt 2>&1
  log "$a read"
done
python -W ignore beta_hedge.py $D/logs_night $D/modular-rolling-y365-001/out se_e8 wta wtan > $L/hedged.txt 2>&1
python -W ignore dsr.py $D/logs_night se_e8 wta wtan > $L/dsr.txt 2>&1
log "round wta all read"
