#!/bin/bash
# 2026-12-08 evening, T4 (2 cores, 12 GB). Two jobs at a time, eager:
#   phase A: H20 resumed from its fold checkpoints (worktree at the commit they were saved at) next to Y365s8
#            (round 19, train stride 8);
#   phase B (after H20): round 18's readings (books_side splits, read_night h10 / h20), then Y365ws8 (wide, stride 8).
# Each finished job is read by read_night.sh. Usage: run_round19.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_round19
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
git -C $R fetch -q origin 4310e91 2>/dev/null || git -C $R fetch -q --unshallow 2>/dev/null
[ -d /content/sha-4310e91 ] || git -C $R worktree add -f /content/sha-4310e91 4310e91 --detach > /dev/null
for a in y365_23_path20 y365_23_path5 wide365_4h_path5; do
  [ -f /content/art/$a/manifest.json ] || cp -r $T/$a /content/art/$a
done
log "artifacts copied"
cfg() {   # cfg NAME ARTIFACT: the repo job config, eager, artifact on local disk
  python3 - "$R/docs/jobs/modular-rolling-$1.json" "/content/cfg/$1.json" "/content/art/$2" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
}
cfg y365h20-001 y365_23_path20; cfg y365s8-001 y365_23_path5; cfg y365ws8-001 wide365_4h_path5
train() {   # train REPO_DIR NAME
  NIG_REPO_DIR=$1 python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$2.json \
    --out $D/modular-rolling-$2/out --max-minutes 900 > $L/$2_train.log 2>&1
  log "$2 train exit $?"
}
(train $R y365s8-001; bash $A/read_night.sh s8 $D/modular-rolling-y365s8-001/out) &
(train /content/sha-4310e91 y365h20-001
 Y=$D/modular-rolling-y365-001/out
 for k in 10 20; do
   O=$D/modular-rolling-y365h$k-001/out
   for c in 0.0016 0.0004; do
     python -W ignore $A/books_side.py $O $O rel $c $k > $D/logs_round18/split_h${k}_rel_$c.txt 2>&1
     python -W ignore $A/books_side.py $Y $Y rel $c $k > $D/logs_round18/split_y365_hold${k}_rel_$c.txt 2>&1
   done
   python -W ignore $A/books_side.py $O $O abs 0.0016 $k > $D/logs_round18/split_h${k}_abs_0.0016.txt 2>&1
 done
 bash $A/read_night.sh h10 $D/modular-rolling-y365h10-001/out
 bash $A/read_night.sh h20 $D/modular-rolling-y365h20-001/out
 log "round 18 read"
 train $R y365ws8-001; bash $A/read_night.sh ws8 $D/modular-rolling-y365ws8-001/out) &
wait
log "round 19 all done"
