#!/bin/bash
# Round 14: the 23-coin artifact rebuilt with close / volume scaled by the coin's trailing 365 days (updated daily,
# ScalingSettings.anchor_days), path labels K = 5, checked against the 23-coin artifact, then Y365 (W2 on it, seeds
# 0 / 1, the fast path). Usage: run_round14.sh [build|train|all]
MODE=${1:-all}
source /content/nig_env.sh
export NIG_REPO_DIR=$(cd "$(dirname "$0")/../../../.." && pwd)   # the job entries read the commit from it
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_round14
mkdir -p $L /content/cfg /content/w96_spill
cd $R
if [ "$MODE" != train ]; then
  [ -d /content/wide/raw_1h ] || { mkdir -p /content/wide; tar xf /content/drive/MyDrive/crypto/wide_raw_1h.tar -C /content/wide; }
  [ -f /content/art1/manifest.json ] || cp -r $T/preprocessing_output_1 /content/art1
  python $A/w96_cfg.py /content/cfg/y365.json 32 /content/y365_art 365
  [ -f /content/y365_art/manifest.json ] || python -m nig_timenet_torch.data.cli build --config /content/cfg/y365.json \
    > $L/build.log 2>&1 || { echo "build failed" >> $L/done.txt; exit 1; }
  [ -f /content/y365_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/y365_art \
    /content/y365_path --bars 5 > $L/path_labels.log 2>&1 || { echo "path labels failed" >> $L/done.txt; exit 1; }
  python $A/wide_check.py /content/art1 /content/y365_art > $L/check.txt 2>&1
  echo "artifact ready $(date +%T)" >> $L/done.txt
fi
if [ "$MODE" != build ]; then
  python3 -c "import json; c=json.load(open('docs/jobs/modular-rolling-y365-001.json'))['config']; c['artifact']='/content/y365_path'; json.dump(c, open('/content/cfg/y365_job.json','w'), indent=1)"
  python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/y365_job.json --out $D/modular-rolling-y365-001/out \
    --max-minutes 600 > $L/train.log 2>&1
  echo "y365 exit $? $(date +%T)" >> $L/done.txt
  for r in read_r6 streak_r6 conc_r6; do PYTHONPATH=src python -u $A/$r.py $D/modular-rolling-y365-001/out > $L/${r}.txt 2>&1; done
  O=$D/modular-rolling-y365-001/out   # the judged book (split, owner 2026-12-07)
  PYTHONPATH=src python -u $A/books_side.py $O $O > $L/books_side.txt 2>&1
  echo "R14 READ DONE" >> $L/done.txt
fi
