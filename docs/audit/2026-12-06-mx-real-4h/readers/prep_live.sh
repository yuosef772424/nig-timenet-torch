#!/bin/bash
# 2026-12-12 (Round LIVE, owner: make the model ready for real trading): refresh the 23 coins' 1 h candles to
# yesterday (data.binance.vision, monthly + daily zips; resumes after the last row of each file), then rebuild the
# Y365 artifact with the same recipe as prep_y365_23.sh (w96_cfg.py window 32, anchor_days 365, path labels K = 5)
# as y365_23_path5_live, check it against y365_23_path5 on the common rows, and copy it to Drive.
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_live
mkdir -p $L /content/cfg /content/w96_spill /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
cd $R
python -c 'import pandas_ta_classic' 2> /dev/null || pip install -q pandas-ta-classic==0.8.32 >> $L/pip.log 2>&1
[ -d /content/wide/raw_1h ] || { mkdir -p /content/wide; tar xf /content/drive/MyDrive/crypto/wide_raw_1h.tar -C /content/wide; }
log "raw extracted"
python $A/w96_cfg.py /content/cfg/live.json 32 /content/live_art 365
python3 -c "import json; p='/content/cfg/live.json'; s=json.load(open(p)); s['runtime']['workers']=1; json.dump(s, open(p,'w'), indent=1)"
python -m nig_timenet_torch.data.cli fetch --config /content/cfg/live.json > $L/fetch.log 2>&1 || { log "fetch failed"; exit 1; }
for c in BTCUSDT OPUSDT; do tail -1 /content/wide/raw_1h/$c.csv >> $L/fetch.log; done
log "fetch done"
python -m nig_timenet_torch.data.cli build --config /content/cfg/live.json > $L/build.log 2>&1 || { log "build failed"; exit 1; }
python -m nig_timenet_torch.data.path_labels /content/live_art /content/art/y365_23_path5_live --bars 5 > $L/path.log 2>&1 \
  || { log "path labels failed"; exit 1; }
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
python $A/wide_check.py /content/art/y365_23_path5 /content/art/y365_23_path5_live > $L/check.txt 2>&1
rm -rf $T/y365_23_path5_live && cp -r /content/art/y365_23_path5_live $T/y365_23_path5_live
log "y365_23_path5_live ready and on Drive"
