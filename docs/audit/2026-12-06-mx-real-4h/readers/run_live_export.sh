#!/bin/bash
# Round LIVE: export a study's fold as the bot's model folder (trade.export, every seed checked), then the parity check
# of the bot's live chain (live_parity.py) against that fold's saved test tables, on the runtime's CPU.
# Usage: run_live_export.sh ARM FOLD   (e.g. live7wd 7; prod 0)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_live
j=modular-rolling-y365$1-001
M=$D/live_model/$1
mkdir -p $M
python -u -m nig_timenet_torch.trade.export /content/cfg/$j.json /content/art/y365_23_path5 $D/$j $2 $M --device cpu \
  > $L/export_$1.txt 2>&1 || { echo "export $1 failed $(date -u +%H:%M)" >> $L/done.txt; exit 1; }
echo "export $1 done $(date -u +%H:%M)" >> $L/done.txt
cd $R/docs/audit/2026-12-06-mx-real-4h/readers
python -u live_parity.py $M /content/wide/raw_1h $D/$j/out $2 4 > $L/parity_$1.txt 2>&1
echo "parity $1 done rc=$? $(date -u +%H:%M)" >> $L/done.txt
