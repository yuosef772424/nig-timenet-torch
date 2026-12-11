#!/bin/bash
# 2026-12-11, T4, after Round WTA's last read (one heavy job at a time). Rounds P0-4 (funding_book.py: funding and the
# execution stress) and P0-3d (beta_hedge.py --proxy btceth) on the e8 and q0123 groups of Round SE.
# FUND: fetch_vision's funding files, from MyDrive/crypto/ext_vision_23.tar (ext/funding_*.parquet).
source /content/nig_env.sh
export OMP_NUM_THREADS=1
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
N=$D/logs_night
L=$D/logs_p04
FUND=/content/fund/ext
mkdir -p $L /content/fund /content/se
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
[ -n "$NO_WAIT" ] || until grep -q 'round wta all read' $D/logs_roundwta/done.txt 2>/dev/null; do sleep 120; done
[ -f $FUND/funding_BTCUSDT.parquet ] || (cd /content/fund && tar xf /content/drive/MyDrive/crypto/ext_vision_23.tar \
  --wildcards 'ext/funding_*')
out() { case $1 in 0|1) echo $D/modular-rolling-y365-001/out;; 2|3) echo $D/modular-rolling-y365b-001/out;;
  4|5) echo $D/modular-rolling-y365c-001/out;; 6|7) echo $D/modular-rolling-y365d-001/out;; esac; }
group() {  # group NAME SEED...: a folder of symlinks to the seeds' fold folders (as run_roundse.sh)
  local g=$1; shift; rm -rf /content/se/$g; mkdir -p /content/se/$g
  for s in "$@"; do ln -s $(out $s)/fold_*_seed_$s /content/se/$g/; done
}
group e8 0 1 2 3 4 5 6 7; group q0123 0 1 2 3
cd $A
log "p04 start"
for g in e8 q0123; do
  python -W ignore funding_book.py $FUND $N se_$g /content/se/$g > $L/funding_$g.txt 2>&1
  log "funding $g exit $?"
done
python -W ignore beta_hedge.py --proxy btceth $N $D/modular-rolling-y365-001/out se_e8 se_q0123 > $L/proxy.txt 2>&1
log "proxy exit $?"
log "p04 all read"
