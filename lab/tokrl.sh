#!/bin/bash
# TOKRL arms (README "TOKRL"): GRPO and the exact control from PANEL-Z, two small processes in parallel.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab
python -W ignore toklm_rl.py --base panelz --mode grpo --note "TOKRL-GRPO" > $L/tokrl_grpo.txt 2>&1 &
python -W ignore toklm_rl.py --base panelz --mode exact --note "TOKRL-EXACT" > $L/tokrl_exact.txt 2>&1 &
wait
cp trials.csv $L/
echo "tokrl done $(date -u +%H:%M)" >> $L/tokrl_grpo.txt
