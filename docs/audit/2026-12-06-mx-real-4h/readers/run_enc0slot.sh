#!/bin/bash
# 2026-12-11, T4. Round ENC0 amendment ENC0-SLOT (PREREGISTERED.md): window_std + SLOT on fold 0, seeds 0-2, one
# rolling process, then enc0.py beside ENC0's none_wstd and ple_wstd.
# Usage: run_enc0slot.sh  (in the background; from a checkout at or after the commit that adds this file)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTHONPATH=/content/nig_venv/lib/python3.13/site-packages:$R/src
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_roundenc0
G=/content/enc0
J=modular-rolling-y365e0wstdslot-001
mkdir -p $L /content/cfg /content/art $G
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
log "enc0 slot start"
[ -f /content/art/y365_23_path5/manifest.json ] || cp -r $T/y365_23_path5 /content/art/
python3 - "$R/docs/jobs/$J.json" /content/cfg/$J.json <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"], c["device"], c["workers"] = None, "cuda", 1
c["artifact"] = "/content/art/y365_23_path5"
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
NIG_REPO_DIR=$R python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$J.json \
  --out $D/$J/out --max-minutes 600 > $L/wstdslot_train.log 2>&1
log "wstdslot train exit $?"
# the three groups (a new machine has no /content/enc0 of run_roundenc0.sh)
for n in none:y365e0wstd ple:y365e0wstdple slot:y365e0wstdslot; do
  g=$G/${n%%:*}_wstd; rm -rf $g; mkdir -p $g
  for s in 0 1 2; do ln -s $D/modular-rolling-${n##*:}-001/out/fold_000_seed_$s $g/; done
done
cd $A
python -W ignore enc0.py none_wstd=$G/none_wstd ple_wstd=$G/ple_wstd slot_wstd=$G/slot_wstd > $L/enc0_slot.txt 2>&1
log "enc0 slot read"
