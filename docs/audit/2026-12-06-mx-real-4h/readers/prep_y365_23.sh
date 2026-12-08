#!/bin/bash
# The 23-coin Y365 artifact rebuilt for the next period's training (2026-12-07). Round 14 built it in /content and
# trained from there; it was never copied to Drive, so the job's artifact path (torch_artifacts/y365_23_path5) did not
# exist after the runtime was recycled. Same recipe as run_round14.sh (w96_cfg.py window 32, anchor_days 365, path
# labels K = 5), one build thread (run_round16.sh: the market-context race), then the check against the 23-coin
# artifact (round 14's had 305 007 rows; MKT_BREADTH_24 / MOM_ORTH_NATR differed on 2-3 % of rows) and the copy.
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_prep
mkdir -p $L /content/cfg /content/w96_spill
cd $R
python -c 'import pandas_ta_classic' 2> /dev/null || pip install -q pandas-ta-classic==0.8.32 >> $L/pip.log 2>&1
[ -d /content/wide/raw_1h ] || { mkdir -p /content/wide; tar xf /content/drive/MyDrive/crypto/wide_raw_1h.tar -C /content/wide; }
[ -f /content/art1/manifest.json ] || cp -r $T/preprocessing_output_1 /content/art1
python $A/w96_cfg.py /content/cfg/y365.json 32 /content/y365_art 365
python3 -c "import json; p='/content/cfg/y365.json'; s=json.load(open(p)); s['runtime']['workers']=1; json.dump(s, open(p,'w'), indent=1)"
[ -f /content/y365_art/manifest.json ] || python -m nig_timenet_torch.data.cli build --config /content/cfg/y365.json \
  > $L/y365_build.log 2>&1 || { echo "y365 build failed $(date +%T)" >> $L/done.txt; exit 1; }
[ -f /content/y365_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/y365_art \
  /content/y365_path --bars 5 > $L/y365_path.log 2>&1 || { echo "y365 path labels failed" >> $L/done.txt; exit 1; }
python $A/wide_check.py /content/art1 /content/y365_art > $L/y365_check.txt 2>&1
[ -d $T/y365_23_path5 ] || cp -r /content/y365_path $T/y365_23_path5
echo "y365_23_path5 ready and on Drive $(date +%T)" >> $L/done.txt
