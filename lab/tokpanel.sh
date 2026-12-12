#!/bin/bash
# TOKPANEL arms (README "TOKPANEL"), two small processes in parallel. Output on Drive.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab
python -W ignore toklm_panel.py --feats all --note "TOKPANEL-ALL" > $L/tokpanel_all.txt 2>&1 &
python -W ignore toklm_panel.py --feats z --note "TOKPANEL-Z" > $L/tokpanel_z.txt 2>&1 &
wait
cp trials.csv $L/
echo "tokpanel done $(date -u +%H:%M)" >> $L/tokpanel_all.txt
