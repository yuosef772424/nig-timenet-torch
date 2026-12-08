#!/bin/bash
# Round 10: build the wide artifact from the downloaded candles (/content/wide/raw_1h, readers/wide_4h.json), add
# path labels K = 5, check it against the 23-coin artifact (readers/wide_check.py), copy it to Drive, run W2w.
# Needs the checkout at the pushed branch HEAD and /content/art1 (the 23-coin artifact).
# Usage: run_round10.sh build | train   (train needs the artifact on Drive; at most 2 training processes a runtime)
MODE=${1:-build}
source /content/nig_env.sh
R=/content/nig-timenet-torch
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts/wide_4h_120_path5
L=$D/logs_wide
mkdir -p $L /content/cfg /content/wide_spill
export NIG_REPO_DIR=$R
cd $R
if [ "$MODE" = build ]; then
# the raw candles were downloaded on another runtime and copied to the shared Drive (data.cli fetch, wide_4h.json)
[ -d /content/wide/raw_1h ] || { mkdir -p /content/wide; tar xf /content/drive/MyDrive/crypto/wide_raw_1h.tar -C /content/wide; }
[ -f /content/art1/manifest.json ] || cp -r /content/drive/MyDrive/crypto_model/torch_artifacts/preprocessing_output_1 /content/art1
[ -f /content/wide_art/manifest.json ] || python -m nig_timenet_torch.data.cli build --config $A/wide_4h.json \
  > $L/build.log 2>&1 || { echo "build failed" >> $L/done.txt; exit 1; }
[ -f /content/wide_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/wide_art /content/wide_path \
  --bars 5 > $L/path_labels.log 2>&1 || { echo "path labels failed" >> $L/done.txt; exit 1; }
python $A/wide_check.py /content/art1 /content/wide_art > $L/wide_check.txt 2>&1
[ -f $T/manifest.json ] || cp -r /content/wide_path $T
echo "artifact ready" >> $L/done.txt
exit 0
fi
[ -f /content/wide_path/manifest.json ] || cp -r $T /content/wide_path
python3 -c "import json; c=json.load(open('docs/jobs/modular-rolling-w2w-001.json'))['config']; c['artifact']='/content/wide_path'; json.dump(c, open('/content/cfg/w2w.json','w'), indent=1)"
python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/w2w.json --out $D/modular-rolling-w2w-001/out \
  --max-minutes 900 > $L/round10-w2w.log 2>&1
echo "round10-w2w exit $?" >> $L/done.txt
