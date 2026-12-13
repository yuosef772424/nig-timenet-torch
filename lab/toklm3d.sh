#!/bin/bash
# After toklm3c.sh: the V3-NOMTP arm again, now saving weights / predictions / reports (lab_runs/), same seed.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab
while pgrep -f "[b]ash /content/lab/toklm3c.sh" > /dev/null; do sleep 30; done
python -W ignore toklm_v3.py --no-mtp --note "TOKLM-V3 no MTP (rerun, saved)" > $L/toklm3_nomtp_saved.txt 2>&1
cp trials.csv $L/
