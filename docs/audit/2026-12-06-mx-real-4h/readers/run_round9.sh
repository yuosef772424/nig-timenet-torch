#!/bin/bash
# Round 9 on the owner's runtime: W3 and W2b in parallel (two processes), logs and outputs on that runtime's Drive.
# Builds /content/art1 (a local copy of preprocessing_output_1) and /content/art1_path (path labels K = 5) if missing,
# as resume_round6.sh does. Needs the checkout at the pushed branch HEAD (colab_ops setup).
source /content/nig_env.sh
R=/content/nig-timenet-torch
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_round9
mkdir -p $L /content/cfg
export NIG_REPO_DIR=$R
cd $R
[ -f /content/art1/manifest.json ] || cp -r /content/drive/MyDrive/crypto_model/torch_artifacts/preprocessing_output_1 /content/art1
[ -f /content/art1_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/art1 /content/art1_path --bars 5 \
  > $L/path_labels.log 2>&1 || { echo "path labels failed" >> $L/done.txt; exit 1; }
for n in w3 w2b; do
  python3 -c "import json; c=json.load(open('docs/jobs/modular-rolling-$n-001.json'))['config']; c['artifact']='/content/art1_path'; json.dump(c, open('/content/cfg/$n.json','w'), indent=1)"
  ( python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$n.json --out $D/modular-rolling-$n-001/out \
      --max-minutes 900 > $L/round9-$n.log 2>&1; echo "round9-$n exit $?" >> $L/done.txt ) &
done
wait
echo "QUEUE9 DONE" >> $L/done.txt
