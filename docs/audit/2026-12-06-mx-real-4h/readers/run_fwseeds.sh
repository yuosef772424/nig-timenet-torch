#!/bin/bash
# 2026-12-11. Round FULL / WD, the printed seed spread (counted for nothing): each of the 8 stacked seeds of FULL and WD
# read alone by read_night.sh (a folder of symlinks to that seed's fold folders, as run_roundse.sh), so the per-seed
# E5 day mean / maxDD / Calmar sit beside Round SE's single seeds of e8. CPU only, no training.
# Usage: run_fwseeds.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_roundfw_stack
cd $A
for a in full wd; do
  for s in 0 1 2 3 4 5 6 7; do
    g=/content/fwseeds/${a}_s$s; rm -rf $g; mkdir -p $g
    ln -s $D/modular-rolling-y365$a-001/stack/out/fold_*_seed_$s $g/
    bash $A/read_night.sh fw_${a}_s$s $g
  done
done
echo "fw seeds read $(date -u +%H:%M)" >> $L/done.txt
