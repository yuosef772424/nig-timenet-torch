#!/bin/bash
# Round 16 (PREREGISTERED.md): Y365 seeds 2 / 3 (Y365b), then Y365 on the 119-coin universe (Y365w), each read with
# the judged split book (normal and under the battery's conditions) and the battery (battery_restore.py).
# One study at a time on the GPU; the wide build runs after Y365b (RAM: a build beside two training processes).
# Usage: run_round16.sh [all|wide]   (on Colab, needs /content/y365_path and the raw candles in /content/wide/raw_1h;
#   wide = from the wide build on, after Y365b ran)
MODE=${1:-all}
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd); A=$R/docs/audit/2026-12-06-mx-real-4h/readers
export NIG_REPO_DIR=$R PYTHONPATH=$R/src
D=/content/drive/MyDrive/crypto/nig_timenet_runs; L=$D/logs_round16
mkdir -p $L /content/cfg; cd $R
job() {   # job id, local artifact
  python3 -c "import json,sys; c=json.load(open(sys.argv[1]))['config']; c['artifact']=sys.argv[2]; json.dump(c, open(sys.argv[3],'w'), indent=1)" \
    docs/jobs/modular-rolling-$1.json $2 /content/cfg/$1.json
  python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$1.json --out $D/modular-rolling-$1/out \
    --max-minutes 720 > $L/$1_train.log 2>&1
  echo "$1 train exit $? $(date +%T)" >> $L/done.txt
}
if [ "$MODE" = all ]; then
job y365b-001 /content/y365_path
for v in "rel 0.0004" "abs 0.0004" "abs 0.0016"; do set -- $v
  python -u $A/books_side.py $D/modular-rolling-y365-001/out $D/modular-rolling-y365b-001/out $1 $2 > $L/split_y365x4_${1}_${2}.txt 2>&1; done
echo "y365x4 read done $(date +%T)" >> $L/done.txt
python -u $A/battery_restore.py docs/jobs/modular-rolling-y365b-001.json /content/y365_path $D/modular-rolling-y365b-001 \
  $D/modular-rolling-y365b-001/battery > $L/y365b_battery.log 2>&1 &
fi
# the data build computes indicators with pandas_ta_classic (not in every runtime)
python -c 'import pandas_ta_classic' 2> /dev/null || pip install -q pandas-ta-classic==0.8.32 >> $L/pip.log 2>&1
python3 - <<'PY'
import json
s = json.load(open("docs/audit/2026-12-06-mx-real-4h/readers/wide_4h.json"))
s["scaling"] = {**s["scaling"], "anchor_days": 365}
s["output"]["path"], s["runtime"]["spill_dir"] = "/content/wide365_art", "/content/wide365_spill"
# one thread: the second try failed in add_market_context ("cannot reindex on an axis with duplicate labels") with
# 2 threads sharing the market frame; every coin reindexes fine in one thread (suspected: a race in the lazy index cache)
s["runtime"]["workers"] = 1
json.dump(s, open("/content/cfg/wide365.json", "w"), indent=1)
PY
[ -f /content/wide365_art/manifest.json ] || python -m nig_timenet_torch.data.cli build --config /content/cfg/wide365.json \
  > $L/wide365_build.log 2>&1 || { echo "wide365 build failed" >> $L/done.txt; exit 1; }
[ -f /content/wide365_path/path_close.npy ] || python -m nig_timenet_torch.data.path_labels /content/wide365_art \
  /content/wide365_path --bars 5 > $L/wide365_path.log 2>&1 || { echo "wide365 path labels failed" >> $L/done.txt; exit 1; }
python $A/wide_check.py /content/wide_path /content/wide365_path > $L/wide365_check.txt 2>&1
echo "wide365 ready $(date +%T)" >> $L/done.txt
wait
job y365w-001 /content/wide365_path
O=$D/modular-rolling-y365w-001/out
for v in "rel 0.0004" "abs 0.0004" "abs 0.0016"; do set -- $v
  python -u $A/books_side.py $O $O $1 $2 > $L/split_y365w_${1}_${2}.txt 2>&1; done
python -u $A/battery_restore.py docs/jobs/modular-rolling-y365w-001.json /content/wide365_path \
  $D/modular-rolling-y365w-001 $D/modular-rolling-y365w-001/battery > $L/y365w_battery.log 2>&1
echo "R16 DONE $(date +%T)" >> $L/done.txt
