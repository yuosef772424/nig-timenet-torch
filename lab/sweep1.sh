#!/bin/bash
# The lab's first sweep (README "First sweep"): folds 0-6 only, CPU (the GPU trains SLOT1K-LR). Output on Drive.
. /content/nig_env.sh
export CUDA_VISIBLE_DEVICES=
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab; mkdir -p $L
run() { echo ">> $*" >> $L/sweep1.txt; nice -n 5 python -W ignore run.py "$@" >> $L/sweep1.txt 2>&1; cp trials.csv $L/; }
run --model rule --param name=m6 sign=1 --note MOM
run --model rule --param name=r1 sign=-1 --note REV
run --model ridge --target rank
run --model ridge --target ret
run --model ridge --target vol
run --model lgbm --target rank
run --model lgbm --target rank --param objective=lambdarank
run --model lgbm --target sign
run --model mlp --target rank --loss mse
run --model mlp --target ret --loss ic
run --model mlp --target ret --loss listnet
run --model mlp --target sign
run --model lgbm --target rank --h 1
run --model lgbm --target rank --h 20
run --model lgbm --target rank --halflife 180 --note recency
run --model ridge --target rank --feats cs
run --model ridge --target vol --note "rerun after the inf fix"
echo "sweep1 done $(date -u +%H:%M)" >> $L/sweep1.txt
