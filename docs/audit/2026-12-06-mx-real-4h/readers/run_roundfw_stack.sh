#!/bin/bash
# 2026-12-11 (amendment 15:05): Round FULL / WD retrained on a T4 with the stacked trainer (rolling.stack_seeds:
# the 8 seeds of a fold in one vmapped step), FULL and WD side by side, new folders <job>/stack/, then read as
# 8-seed ensembles with read_night.sh, hedged with beta_hedge.py beside the reference e8, and dsr.py.
# Resume (2026-12-11 19:50: the first T4 was lost at 18:55 while Drive was full, FULL in fold 5, WD in fold 6): a
# fold x seed with a fold_row.json is skipped, the others resume from their checkpoints (NIG_RESUME_ALLOW_CODE_SHA=1
# when the code moved on). SEQ=1 trains the arms one after the other (beside another job on a 12 GB runtime).
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_roundfw_stack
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
c["device"], c["workers"] = "cuda", 1
c["rolling"]["stack_seeds"] = True
c["run_dir"] = c["run_dir"].replace("/train", "/stack/train")
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$j.json --out $D/$j/stack/out \
    --max-minutes 1200 > $L/$1_train.log 2>&1
  log "$1 train exit $?"
}
if [ "${SEQ:-0}" = 1 ]; then train wd; train full; else train full & train wd & wait; fi
cd $A
for a in full wd; do
  bash $A/read_night.sh $a $D/modular-rolling-y365$a-001/stack/out
  log "$a read"
done
python -W ignore beta_hedge.py $D/logs_night $D/modular-rolling-y365-001/out se_e8 full wd > $L/hedged.txt 2>&1
python -W ignore dsr.py $D/logs_night se_e8 full wd > $L/dsr.txt 2>&1
log "round fw all read"
