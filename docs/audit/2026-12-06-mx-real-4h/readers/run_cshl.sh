#!/bin/bash
# 2026-12-11. Rounds CS / HL (PREREGISTERED.md): cs_heads.py and hl_heads.py on Y365's four seeds (judged), then on
# every other study with 7 folds of saved test tables (its own seeds; printed, counted for nothing) and on ADDSTD /
# ADDSTDRMS (3 folds). CPU only, no training. Outputs: logs_bat/cs_<name>.txt, hl_<name>.txt, inventory.txt.
# Usage: run_cshl.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_bat
mkdir -p $L
cd $A
python -W ignore cs_heads.py $D/modular-rolling-y365-001/out $D/modular-rolling-y365b-001/out > $L/cs_y365.txt 2>&1
python -W ignore hl_heads.py $D/modular-rolling-y365-001/out $D/modular-rolling-y365b-001/out > $L/hl_y365.txt 2>&1
echo "cshl y365 done $(date -u +%H:%M)" >> $L/done_cshl.txt
: > $L/inventory.txt
for d in $D/modular-rolling-*; do
  n=$(basename $d); o=$d/out; [ -d $d/stack/out ] && o=$d/stack/out
  [ -d $o ] || continue
  nf=$(ls $o/fold_*_seed_*/test_table.parquet 2>/dev/null | sed 's#.*/\(fold_[0-9]*\)_seed_.*#\1#' | sort -u | wc -l)
  ns=$(ls -d $o/fold_000_seed_* 2>/dev/null | wc -l)
  echo "$n folds $nf seeds@fold0 $ns ckpt $(find $d -name ckpt -type d 2>/dev/null | wc -l)" >> $L/inventory.txt
  case $n in modular-rolling-y365-001|modular-rolling-y365b-001) continue;; esac
  case $n in *addstd*) ;; *) [ "$nf" -ge 7 ] || continue;; esac
  s=${n#modular-rolling-}; s=${s%-001}
  python -W ignore cs_heads.py $o > $L/cs_$s.txt 2>&1
  python -W ignore hl_heads.py $o > $L/hl_$s.txt 2>&1
  echo "cshl $s done $(date -u +%H:%M)" >> $L/done_cshl.txt
done
echo "cshl all done $(date -u +%H:%M)" >> $L/done_cshl.txt
