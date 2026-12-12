#!/bin/bash
# Round LABF7 (PREREGISTERED.md): C1 seeds 1-3 on folds 0-6, then C1 / C2 with fold 7. CPU.
. /content/nig_env.sh
export CUDA_VISIBLE_DEVICES=
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab; mkdir -p $L
run() { echo ">> $*" >> $L/f7.txt; nice -n 5 python -W ignore run.py --profile "$@" >> $L/f7.txt 2>&1; cp trials.csv $L/; }
for s in 1 2 3; do run --model mlp --target sign --param seed=$s --note "LABF7 C1 seed $s"; done
run --model mlp --target sign --holdout --note "LABF7 C1 fold 7"
run --model lgbm --target rank --holdout --note "LABF7 C2 fold 7"
echo "f7 done $(date -u +%H:%M)" >> $L/f7.txt
