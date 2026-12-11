#!/bin/bash
# 2026-12-11, T4, after run_p04.sh ("p04 all read"): the full reads of Round W128 that the 2026-12-10 runtime lost.
# Y128 (14 fold-seeds) as y128full; L128 seed 1 alone as l128s1 (seed 0 never finished). Output in logs_night.
source /content/nig_env.sh
D=/content/drive/MyDrive/crypto/nig_timenet_runs
A=$(cd "$(dirname "$0")" && pwd)
until grep -q 'p04 all read' $D/logs_p04/done.txt 2>/dev/null; do sleep 120; done
rm -rf /content/se/l128s1 && mkdir -p /content/se/l128s1
ln -s $D/modular-rolling-l128-001/out/fold_*_seed_1 /content/se/l128s1/
bash $A/read_night.sh y128full $D/modular-rolling-y128-001/out
bash $A/read_night.sh l128s1 /content/se/l128s1
echo "w128 full read $(date -u +%H:%M)" >> $D/logs_p04/done.txt
