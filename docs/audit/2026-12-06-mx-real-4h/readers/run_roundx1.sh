#!/bin/bash
# 2026-12-08 night, T4 (2 cores, 12 GB). Round X1 arm (PREREGISTERED.md "Round X1 arm"): fetch the funding / metrics
# files (fetch_vision.py, kept on Drive as ext_vision_23.tar), build y365_23_x1 (data.external_channels), then
# X1s8 (seeds 0 / 1) and X1s8b (seeds 2 / 3) side by side, eager, and read_night.sh x1x4. Usage: run_roundx1.sh  (bg)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
X=$R/docs/audit/2026-12-08-external-features
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundx1
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
cd $R
TAR=/content/drive/MyDrive/crypto/ext_vision_23.tar
if [ ! -f /content/ext/metrics_OPUSDT.parquet ]; then
  if [ -f $TAR ]; then tar xf $TAR -C /content
  else python -u $X/fetch_vision.py /content/ext > $L/fetch.log 2>&1 || { log "fetch failed"; exit 1; }
       tar cf $TAR -C /content ext; fi
fi
log "ext files ready"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
[ -f /content/art/y365_23_x1/manifest.json ] || python -u -m nig_timenet_torch.data.external_channels \
  /content/art/y365_23_path5 /content/art/y365_23_x1 --ext /content/ext > $L/x1_build.log 2>&1 \
  || { log "x1 build failed"; exit 1; }
[ -d $T/y365_23_x1 ] || cp -r /content/art/y365_23_x1 $T/y365_23_x1
log "y365_23_x1 built"
cfg() {   # cfg NAME: the repo job config, eager, artifact on local disk
  python3 - "$R/docs/jobs/modular-rolling-$1.json" "/content/cfg/$1.json" /content/art/y365_23_x1 <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
}
train() {
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$1.json \
    --out $D/modular-rolling-$1/out --max-minutes 900 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
cfg y365x1s8-001; cfg y365x1s8b-001
train y365x1s8-001 &
train y365x1s8b-001 &
wait
bash $A/read_night.sh x1x4 $D/modular-rolling-y365x1s8-001/out $D/modular-rolling-y365x1s8b-001/out
log "round x1 all done"
