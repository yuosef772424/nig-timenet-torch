#!/bin/bash
# 2026-12-08 night, T4. Round X2 (the TOP_LS overlay on E5, no training) on Y365's four seeds, then round R1
# (PREREGISTERED.md "Round R1"): R1s8 (seeds 0 / 1) and R1s8b (seeds 2 / 3) side by side, eager, artifact
# y365_23_path5 on local disk, then read_night.sh r1x4. Usage: run_roundr1.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundr1
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
cd $A
[ -f /content/x1_panel.parquet ] || python -W ignore $R/docs/audit/2026-12-08-external-features/screen_x1.py \
  /content/ext /content/x1_panel.parquet > /dev/null 2>&1
for t in y365:modular-rolling-y365-001,modular-rolling-y365b-001 s8x4:modular-rolling-y365s8-001,modular-rolling-y365s8b-001; do
  n=${t%%:*}; r=${t#*:}
  OMP_NUM_THREADS=1 python -W ignore x2_overlay.py /content/x1_panel.parquet $D/${r%%,*}/out $D/${r#*,}/out \
    > $L/x2_$n.txt 2>&1
done
log "x2 read"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
cfg() {
  python3 - "$R/docs/jobs/modular-rolling-$1.json" "/content/cfg/$1.json" /content/art/y365_23_path5 <<'PY'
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
cfg y365r1s8-001; cfg y365r1s8b-001
train y365r1s8-001 &
train y365r1s8b-001 &
wait
bash $A/read_night.sh r1x4 $D/modular-rolling-y365r1s8-001/out $D/modular-rolling-y365r1s8b-001/out
log "round r1 all done"
