#!/bin/bash
# TOKLM arms (README "TOKLM"): the experts arm and the dense control, in parallel on the GPU. Output on Drive.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab; mkdir -p $L
python -W ignore -c "import toklm; toklm.phase_returns()"
python -W ignore toklm.py --note "TOKLM experts" > $L/toklm_moe.txt 2>&1 &
python -W ignore toklm.py --dense --note "TOKLM dense control" > $L/toklm_dense.txt 2>&1 &
wait
cp trials.csv $L/
echo "toklm1 done $(date -u +%H:%M)" >> $L/toklm_moe.txt
