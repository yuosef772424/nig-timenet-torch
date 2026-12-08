#!/bin/bash
# Resume the night's jobs on a small GPU runtime (2026-12-08: T4, 2 cores, 12 GB): Y365c next to H10, then H20, each
# from a checkout at the commit its fold checkpoints were saved at (the run identity holds the commit; src/ is
# identical), eager (compile is a resume field: with 2 cores six compiling processes left the GPU idle). Then round
# 18's pre-registered split readings. The end readings are night_watch.sh's.
# Needs: git worktrees /content/sha-1ed709c and /content/sha-4310e91. Usage: run_night2.sh
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
mkdir -p /content/cfg $D/logs_night
for n in y365c-001 y365h10-001 y365h20-001; do
  python3 - "$R/docs/jobs/modular-rolling-$n.json" "/content/cfg/$n.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
done
train() {   # train SHA NAME LOG
  NIG_REPO_DIR=/content/sha-$1 python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$2.json \
    --out $D/modular-rolling-$2/out --max-minutes 900 > $3 2>&1
  echo "$2 train exit $? $(date -u +%H:%M)" >> $D/logs_night/train_done.txt
}
train 1ed709c y365c-001 $D/logs_cpu/y365c-001_train.log &
(train 4310e91 y365h10-001 $D/logs_round18/y365h10-001_train.log
 train 4310e91 y365h20-001 $D/logs_round18/y365h20-001_train.log) &
wait
Y=$D/modular-rolling-y365-001/out
L=$D/logs_round18
for k in 10 20; do
  O=$D/modular-rolling-y365h$k-001/out
  for c in 0.0016 0.0004; do
    python -W ignore $A/books_side.py $O $O rel $c $k > $L/split_h${k}_rel_$c.txt 2>&1
    python -W ignore $A/books_side.py $Y $Y rel $c $k > $L/split_y365_hold${k}_rel_$c.txt 2>&1
  done
  python -W ignore $A/books_side.py $O $O abs 0.0016 $k > $L/split_h${k}_abs_0.0016.txt 2>&1
done
echo "round 18 read done $(date -u +%H:%M)" >> $L/done.txt
