#!/bin/bash
# Round 12: the 96-bar artifact (23 coins, the raw candles of round 10) and its 32-bar twin from the same build path,
# path labels K = 5 on both, a check of each against the 23-coin artifact, copied to Drive.
# Usage: run_round12.sh   (build only; the arms W96 / W32r run with the fast path, PREREGISTERED.md "Round 12")
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_round12
T=/content/drive/MyDrive/crypto_model/torch_artifacts
mkdir -p $L /content/cfg /content/w96_spill
cd $R
[ -d /content/wide/raw_1h ] || { mkdir -p /content/wide; tar xf /content/drive/MyDrive/crypto/wide_raw_1h.tar -C /content/wide; }
[ -f /content/art1/manifest.json ] || cp -r $T/preprocessing_output_1 /content/art1
for W in 96 32; do
  python $A/w96_cfg.py /content/cfg/w$W.json $W /content/w${W}_art
  [ -f /content/w${W}_art/manifest.json ] || python -m nig_timenet_torch.data.cli build --config /content/cfg/w$W.json \
    > $L/build_w$W.log 2>&1 || { echo "build w$W failed" >> $L/done.txt; exit 1; }
  [ -f /content/w${W}_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/w${W}_art \
    /content/w${W}_path --bars 5 > $L/path_labels_w$W.log 2>&1 || { echo "path labels w$W failed" >> $L/done.txt; exit 1; }
  python $A/wide_check.py /content/art1 /content/w${W}_art > $L/check_w$W.txt 2>&1
  [ -f $T/w${W}_23_path5/manifest.json ] || cp -r /content/w${W}_path $T/w${W}_23_path5
done
echo "artifacts ready" >> $L/done.txt
