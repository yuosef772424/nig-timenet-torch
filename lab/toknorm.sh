#!/bin/bash
# TOKNORM arms (README "TOKNORM"): V3-SCALE with per-coin logret_std tokens, two small processes in parallel.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab
python -W ignore toklm_v3.py --width scaling --norm coin --note "TOKNORM-COIN" > $L/toknorm_coin.txt 2>&1 &
python -W ignore toklm_v3.py --width scaling --norm trail --note "TOKNORM-TRAIL" > $L/toknorm_trail.txt 2>&1 &
wait
cp trials.csv $L/
echo "toknorm done $(date -u +%H:%M)" >> $L/toknorm_coin.txt
