#!/bin/bash
# Round 13: W2's trained fold models (seeds 0-3) on coins they never saw (readers/unseen_coins.py), then the readings.
# Needs on Drive: the 23-coin artifact with path labels, the wide artifact (round 10), W2 / W2b run folders.
# Usage: run_round13.sh   (inference only; one process; logs in logs_round13/)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_round13
O=$D/round13-unseen
mkdir -p $L
cd $R
# the 23-coin artifact with path labels K = 5 as W2 trained on it (built from preprocessing_output_1; kept on Drive)
if [ ! -f /content/art1_path/manifest.json ]; then
  if [ -f $T/preprocessing_output_1_path5/manifest.json ]; then cp -r $T/preprocessing_output_1_path5 /content/art1_path
  else
    [ -f /content/art1/manifest.json ] || cp -r $T/preprocessing_output_1 /content/art1
    python -m nig_timenet_torch.data.path_labels /content/art1 /content/art1_path --bars 5 > $L/path_labels.log 2>&1 \
      || { echo "path labels failed" >> $L/done.txt; exit 1; }
    cp -r /content/art1_path $T/preprocessing_output_1_path5
  fi
fi
[ -f /content/wide_path/manifest.json ] || cp -r $T/wide_4h_120_path5 /content/wide_path
PYTHONPATH=$R/src python -u $A/unseen_coins.py docs/jobs/modular-rolling-w2-001.json /content/art1_path /content/wide_path \
  $O 0:$D/modular-rolling-w2-001/train 1:$D/modular-rolling-w2-001/train 2:$D/modular-rolling-w2b-001/train \
  3:$D/modular-rolling-w2b-001/train > $L/unseen.log 2>&1 || { echo "unseen failed" >> $L/done.txt; exit 1; }
for g in old new; do
  PYTHONPATH=$R/src python -u $A/seeds4.py $O/$g $O/$g > $L/seeds4_$g.txt 2>&1
  PYTHONPATH=$R/src python -u $A/read_r6.py $O/$g > $L/read_r6_$g.txt 2>&1
  PYTHONPATH=$R/src python -u $A/conc_r6.py $O/$g > $L/conc_r6_$g.txt 2>&1
done
echo "R13 DONE" >> $L/done.txt
