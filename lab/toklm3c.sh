#!/bin/bash
# After toklm3.sh's second pair: the V3 arm (rerun: the SCALE arm's kernel fault killed it), then V3-SCALE ALONE
# (all sizes now multiples of 16). Output on Drive.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab
while pgrep -f "[b]ash /content/lab/toklm3.sh" > /dev/null; do sleep 30; done
python -W ignore toklm_v3.py --note "TOKLM-V3 (rerun)" > $L/toklm3_v3.txt 2>&1
python -W ignore toklm_v3.py --width scaling --note "TOKLM-V3 scaling width (sizes x16)" > $L/toklm3_scale.txt 2>&1
cp trials.csv $L/
echo "toklm3c done $(date -u +%H:%M)" >> $L/toklm3_scale.txt
