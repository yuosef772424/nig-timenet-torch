#!/bin/bash
# 2026-12-11, T4. Round ENC0 (PREREGISTERED.md "Round ENC0", owner: three seeds on fold 0 with per-window std / RMS
# normalisation, to test ENC reliably): five fold-0 jobs in turn (window_std, window_std + PLE, window_rms,
# window_rms + PLE, PLE seed 2), one rolling process at a time (WORKERS 1 on a 12 GB runtime beside other jobs), then
# enc0.py once Round ENC's PLE fold 0 (seeds 0 / 1) exists.
# Usage: [ARMS="wstd wstdple"] [READ=0] run_roundenc0.sh  (in the background; from a checkout that has
# stem.input_scaler window_std / window_rms). ARMS splits the grid over runtimes (each job on ONE runtime only: two
# runtimes must never train the same job); READ=0 skips the reading (the runtime that reads waits for every job).
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundenc0
G=/content/enc0
mkdir -p $L /content/cfg /content/art $G
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "round enc0 start"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
for a in ${ARMS:-wstd wstdple wrms wrmsple ple2}; do
  J=modular-rolling-y365e0$a-001
  python3 - "$R/docs/jobs/$J.json" /content/cfg/$J.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"], c["device"], c["workers"] = None, "cuda", 1
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
  NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$J.json \
    --out $D/$J/out --max-minutes 600 > $L/${a}_train.log 2>&1
  log "$a train exit $?"
done
[ "${READ:-1}" = 1 ] || exit 0
need="$D/modular-rolling-y365ple-001/out/fold_000_seed_1 $D/modular-rolling-y365e0ple2-001/out/fold_000_seed_2"
for a in wstd wstdple wrms wrmsple; do need="$need $D/modular-rolling-y365e0$a-001/out/fold_000_seed_2"; done
for d in $need; do until [ -f $d/test_table.parquet ]; do sleep 120; done; done
group() {  # group NAME DIR:SEED ...
  local g=$1; shift; rm -rf $G/$g; mkdir -p $G/$g
  for p in "$@"; do ln -s ${p%:*}/fold_000_seed_${p##*:} $G/$g/; done
}
group none_train $D/modular-rolling-y365-001/out:0 $D/modular-rolling-y365-001/out:1 $D/modular-rolling-y365b-001/out:2
group ple_train $D/modular-rolling-y365ple-001/out:0 $D/modular-rolling-y365ple-001/out:1 \
  $D/modular-rolling-y365e0ple2-001/out:2
for n in wstd wrms; do
  group none_$n $D/modular-rolling-y365e0$n-001/out:0 $D/modular-rolling-y365e0$n-001/out:1 \
    $D/modular-rolling-y365e0$n-001/out:2
  group ple_$n $D/modular-rolling-y365e0${n}ple-001/out:0 $D/modular-rolling-y365e0${n}ple-001/out:1 \
    $D/modular-rolling-y365e0${n}ple-001/out:2
done
cd $A
python -W ignore enc0.py none_train=$G/none_train ple_train=$G/ple_train none_wstd=$G/none_wstd ple_wstd=$G/ple_wstd \
  none_wrms=$G/none_wrms ple_wrms=$G/ple_wrms > $L/enc0.txt 2>&1
log "round enc0 all read"
