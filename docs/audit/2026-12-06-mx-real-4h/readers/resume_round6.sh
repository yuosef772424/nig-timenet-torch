#!/bin/bash
# Resume round 6 (W1 / W2) on a fresh Colab runtime, after `colab_ops setup <branch>` (Drive mounted).
# Run on the runtime: bash /content/nig-timenet-torch/docs/audit/2026-12-06-mx-real-4h/readers/resume_round6.sh
# The jobs resume from their Drive checkpoints only at the commit they ran on (the code sha is in the run identity).
set -e
R=/content/nig-timenet-torch
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_round6
cp "$R/docs/audit/2026-12-06-mx-real-4h/readers/"*.py /content/          # the readers, before the checkout
git -C $R show HEAD:src/nig_timenet_torch/trainer/switches.py > /content/switches_fixed.py   # the EMA resume fix
git -C $R checkout -q 9e69f1c
# the EMA resume fix in the working tree only: the run identity keeps code sha 9e69f1c (git rev-parse HEAD), and the
# fix changes only where the EMA copy lives after a resume (switches.py differs from 9e69f1c by this fix alone)
cp /content/switches_fixed.py $R/src/nig_timenet_torch/trainer/switches.py
. /content/nig_env.sh
export NIG_REPO_DIR=$R
mkdir -p /content/cfg $L
[ -f /content/art1_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/art1 /content/art1_path --bars 5
cd $R
for a in w1 w2; do
  python3 -c "import json; c=json.load(open('docs/jobs/modular-rolling-$a-001.json'))['config']; c['artifact']='/content/art1_path'; json.dump(c, open('/content/cfg/$a.json','w'), indent=1)"
  ( python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$a.json --out $D/modular-rolling-$a-001/out \
      --max-minutes 300 > $L/round6-$a.log 2>&1; echo "round6-$a exit $?" >> $L/done.txt ) &
done
wait                                   # run it with colab_ops start: it ends when both jobs end
echo "QUEUE6 DONE" >> $L/done.txt
