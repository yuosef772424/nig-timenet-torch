#!/bin/bash
# Round ARCH: one process a quarter and seed, four at a time. arch_stage.sh ROOT OUT ARMS "SEEDS" "QUARTERS" [options]
root=$1; out=$2; arms=$3; seeds=$4; quarters=$5; shift 5
for s in $seeds; do for q in $quarters; do echo "$s $q"; done; done |
  xargs -P 4 -L 1 bash -c 'python -W ignore lab/arch/arch_train.py "$0" "$1" "$2" "${@: -2:1}" "${@: -1}" "${@:3:$#-4}"' "$root" "$out" "$arms" "$@"
