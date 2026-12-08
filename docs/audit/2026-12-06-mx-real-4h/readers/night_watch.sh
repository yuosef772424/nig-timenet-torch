#!/bin/bash
# Waits for the night's jobs (Y365c, round 18) and runs read_night.sh on each as it finishes (2026-12-08).
# A new file, so the running job scripts are not touched. Usage: night_watch.sh  (in the background)
A=$(cd "$(dirname "$0")" && pwd)
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_night
mkdir -p $L
rows() { ls $D/modular-rolling-$1-001/out/fold_*/fold_row.json 2>/dev/null | wc -l; }
c_done=0; r_done=0
while [ $c_done = 0 ] || [ $r_done = 0 ]; do
  if [ $c_done = 0 ] && [ "$(rows y365c)" -ge 14 ] && ! pgrep -f "rolling --config /content/cfg/y365c" > /dev/null; then
    bash $A/read_night.sh y365c $D/modular-rolling-y365c-001/out
    bash $A/read_night.sh y365x6 $D/modular-rolling-y365-001/out $D/modular-rolling-y365b-001/out \
      $D/modular-rolling-y365c-001/out
    c_done=1
  fi
  if [ $r_done = 0 ] && [ "$(rows y365h10)" -ge 14 ] && [ "$(rows y365h20)" -ge 14 ] \
      && ! pgrep -f "y365h[12]0" > /dev/null; then
    bash $A/read_night.sh h10 $D/modular-rolling-y365h10-001/out
    bash $A/read_night.sh h20 $D/modular-rolling-y365h20-001/out
    r_done=1
  fi
  echo "watch $(date -u +%H:%M) y365c $(rows y365c)/14 h10 $(rows y365h10)/14 h20 $(rows y365h20)/14" > $L/watch.txt
  sleep 300
done
echo "all read $(date -u +%H:%M)" >> $L/done.txt
