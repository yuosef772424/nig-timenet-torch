#!/bin/bash
# Round 18 (PREREGISTERED.md): H10 and H20 side by side on one GPU (seeds 0 / 1, the fast path), then the split
# book at the arm's hold, and Y365's own seeds 0 / 1 at the same holds (the like-for-like comparison). Needs a GPU
# runtime and `colab_ops setup <branch> --no-artifact` (the artifacts are read from Drive).
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export NIG_REPO_DIR=$R
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_round18
mkdir -p $L /content/cfg
cd $R
job() {   # job NAME: the job file's config, trained into $D/modular-rolling-NAME/out
  python3 -c "import json; c=json.load(open('docs/jobs/modular-rolling-$1.json'))['config']; json.dump(c, open('/content/cfg/$1.json','w'), indent=1)"
  python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$1.json --out $D/modular-rolling-$1/out \
    --max-minutes 600 > $L/$1_train.log 2>&1
  echo "$1 train exit $? $(date +%T)" >> $L/done.txt
}
job y365h10-001 &
job y365h20-001 &
wait
Y=$D/modular-rolling-y365-001/out
for k in 10 20; do
  O=$D/modular-rolling-y365h$k-001/out
  for c in 0.0016 0.0004; do
    python -W ignore $A/books_side.py $O $O rel $c $k > $L/split_h${k}_rel_$c.txt 2>&1
    python -W ignore $A/books_side.py $Y $Y rel $c $k > $L/split_y365_hold${k}_rel_$c.txt 2>&1
  done
  python -W ignore $A/books_side.py $O $O abs 0.0016 $k > $L/split_h${k}_abs_0.0016.txt 2>&1
done
echo "round 18 read done $(date +%T)" >> $L/done.txt
