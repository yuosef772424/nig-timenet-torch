#!/bin/bash
# 2026-12-11. Round SZ (PREREGISTERED.md): sizing.py on the two eight-seed Y365 draws (e8, WD; judged) and on Y365's
# four seeds (printed). CPU only. Outputs logs_bat/sz_<name>.txt. Usage: run_sz.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_bat
cd $R/docs/audit/2026-12-06-mx-real-4h/readers
python -W ignore sizing.py $D/modular-rolling-y365{,b,c,d}-001/out > $L/sz_e8.txt 2>&1 &
python -W ignore sizing.py $D/modular-rolling-y365wd-001/stack/out > $L/sz_wd.txt 2>&1 &
python -W ignore sizing.py $D/modular-rolling-y365{,b}-001/out > $L/sz_y365.txt 2>&1
wait
echo "sz done $(date -u +%H:%M)" >> $L/done_sz.txt
