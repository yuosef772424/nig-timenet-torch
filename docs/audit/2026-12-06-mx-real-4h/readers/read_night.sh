#!/bin/bash
# The end-of-night readings of a finished job (2026-12-08): 17g / 17h's K (ens_filters), the netted and marked
# account (17i-17k: netted, account, combo) and the dynamic exit (17l: dynamic). Usage: read_night.sh TAG OUT [OUT ...]
# Output: MyDrive/crypto/nig_timenet_runs/logs_night/TAG_*.txt
source /content/nig_env.sh
export OMP_NUM_THREADS=1
A=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$(cd "$A/../../../.." && pwd)/src   # this checkout
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_night
mkdir -p $L
T=$1; shift
cd $A
python -W ignore ens_filters.py "$@" > $L/${T}_ens_filters.txt 2>&1
python -W ignore dynamic.py "$@" > $L/${T}_dynamic.txt 2>&1
python -W ignore netted.py "$@" $L/${T}_days.parquet > $L/${T}_netted.txt 2>&1
python -W ignore account.py $L/${T}_days.parquet _mark_net_ > $L/${T}_account.txt 2>&1
python -W ignore combo.py $L/${T}_days.parquet $L/${T}_netted.txt > $L/${T}_combo.txt 2>&1
echo "$T read $(date -u +%H:%M)" >> $L/done.txt
