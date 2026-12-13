#!/bin/bash
# TOKDEPTH arms (README "TOKDEPTH"): one at a time (the 16-wide model is new on the GPU kernels). Output on Drive.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab
python -W ignore toklm_v3.py --width 16 --layers 12 --note "TOKDEPTH D12" > $L/tokdepth_d12.txt 2>&1
python -W ignore toklm_v3.py --width 16 --layers 6 --note "TOKDEPTH D6" > $L/tokdepth_d6.txt 2>&1
cp trials.csv $L/
echo "tokdepth done $(date -u +%H:%M)" >> $L/tokdepth_d6.txt
