#!/bin/bash
# Profile of the sweep's leaders (lead 2026-12-12): is the book the same "buy the strongest" bet as E5? Folds 0-6, CPU.
. /content/nig_env.sh
export CUDA_VISIBLE_DEVICES=
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab; mkdir -p $L
run() { echo ">> $*" >> $L/profile1.txt; nice -n 5 python -W ignore run.py --profile "$@" >> $L/profile1.txt 2>&1; cp trials.csv $L/; }
run --model rule --param name=m6 sign=1 --note "MOM profile"
run --model mlp --target sign --note profile
run --model lgbm --target sign --note profile
run --model lgbm --target rank --note profile
run --model mlp --target ret --loss ic --note profile
run --model ridge --target vol --note "rerun after the inf fix"
echo "profile1 done $(date -u +%H:%M)" >> $L/profile1.txt
