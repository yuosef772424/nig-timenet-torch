#!/bin/bash
# Round BAT (PREREGISTERED.md): the battery on every recent study whose checkpoints are on Drive, CPU runtime, at most 2
# studies at a time, 3 threads each. No credentials in this file. Usage: run_bat.sh [STUDY ...]  (default: the order of
# the pre-registration, then FULL / WD, then every other modular-rolling-* study with checkpoints). A one-study run:
# run_bat.sh modular-rolling-y365c-001. P (studies at a time, default 2) and THREADS (default 3) fit the runtime's cores;
# a stacked study (rolling.stack_seeds) is read from its <study>/stack folder (lead, 2026-12-11).
source /content/nig_env.sh
A=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$A/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$REPO/src
export OMP_NUM_THREADS=${THREADS:-3} MKL_NUM_THREADS=${THREADS:-3}
R=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$R/logs_bat
mkdir -p $L /content/bat

one() {
  s=$1                                   # study name without the modular-rolling- prefix and the -001 suffix: full dir name
  root=$R/$s
  [ -d "$root/stack/train" ] && root=$root/stack   # stacked seeds: train / out under stack/
  job=$REPO/docs/jobs/$s.json
  if [ ! -f "$job" ] || [ ! -d "$root/train" ] || [ -z "$(find "$root/train" -name ckpt -type d 2>/dev/null | head -1)" ]; then
    echo "$s skipped (no job json or no checkpoints) $(date -u +%H:%M)" >> $L/done.txt; return
  fi
  art=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['config']['artifact'])" "$job")
  dest=/content/bat/$s
  mkdir -p $dest $L/$s
  python -W ignore $A/battery_restore.py "$job" "$art" "$root" "$dest" > $L/$s/restore_log.txt 2>&1
  rc=$?
  for d in $dest/fold_*_seed_*; do
    [ -d "$d" ] || continue
    mkdir -p $L/$s/$(basename $d)
    cp $d/battery_report.txt $d/battery_profit.json $L/$s/$(basename $d)/ 2>/dev/null
  done
  echo "$s done rc=$rc $(date -u +%H:%M)" >> $L/done.txt
}
export -f one
export A REPO R L

if [ $# -gt 0 ]; then LIST="$*"; else
  FIRST="y365c y365s8 y365s8b y365h10 y365h20 y365xes8 y365xes8b y365ws8 y365ple y365e0ple2 y365slot y365e0wstdslot y365wstd y365e0wstd y365e0wstdple y365gru y365gru0 y365addstd y365addstdrms y365full y365wd"
  LIST=""
  for x in $FIRST; do LIST="$LIST modular-rolling-$x-001"; done
  for d in $R/modular-rolling-*; do
    n=$(basename $d)
    case " $LIST " in *" $n "*) continue;; esac
    LIST="$LIST $n"
  done
fi
echo $LIST | tr ' ' '\n' | xargs -P ${P:-2} -I{} bash -c 'one {}'
echo "run_bat finished $(date -u +%H:%M)" >> $L/done.txt
