#!/bin/bash
# Round 8 on one Colab runtime: H24 and H25s in parallel (two processes), logs and outputs on Drive.
# Needs /content/art1_path (resume_round6.sh builds it) and the checkout at the pushed branch HEAD.
source /content/nig_env.sh
R=/content/nig-timenet-torch
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_round8
mkdir -p $L /content/cfg
export NIG_REPO_DIR=$R
cd $R
A=docs/audit/2026-12-06-mx-real-4h/readers
[ -f /content/art1_last16/manifest.json ] || python $A/crop_window.py /content/art1_path /content/art1_last16 --bars 16 \
  > $L/crop.log 2>&1 || { echo "crop failed" >> $L/done.txt; exit 1; }
for a in h24:/content/art1_path h25s:/content/art1_last16; do
  n=${a%%:*}; art=${a#*:}
  python3 -c "import json; c=json.load(open('docs/jobs/modular-rolling-$n-001.json'))['config']; c['artifact']='$art'; json.dump(c, open('/content/cfg/$n.json','w'), indent=1)"
  ( python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$n.json --out $D/modular-rolling-$n-001/out \
      --max-minutes 900 > $L/round8-$n.log 2>&1; echo "round8-$n exit $?" >> $L/done.txt ) &
done
wait
echo "QUEUE8 DONE" >> $L/done.txt
