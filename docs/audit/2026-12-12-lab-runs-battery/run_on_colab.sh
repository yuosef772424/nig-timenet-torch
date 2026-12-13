#!/usr/bin/env bash
# Writes the raw reports INTO each run folder of lab_runs on Drive (beside fold_*/), on a Colab runtime with Drive mounted.
# Before: the code of this branch on the runtime, e.g. `colab_ops setup claude/trusting-wozniak-mcxni3 --no-artifact`.
# Run:    bash docs/audit/2026-12-12-lab-runs-battery/run_on_colab.sh      (CPU is enough; about 10-15 min for 13 runs)
set -e
DRIVE=${DRIVE:-/content/drive/MyDrive/crypto}
RUNS=${RUNS:-$DRIVE/nig_timenet_runs/lab_runs}
RAW=${RAW:-$DRIVE/feature_store/raw_1h/Large_Caps}
[ -f /content/nig_env.sh ] && . /content/nig_env.sh
cd "${REPO:-/content/nig-timenet-torch}"
# --out = the lab_runs folder itself: the files of <run> land in lab_runs/<run>/ (battery_report.txt, battery_profit.json,
# check_report.txt, battery_table_{val,test}.parquet), then the legacy report + figures and the latest-samples report.
python -u -m nig_timenet_torch.workflow.lab_battery --runs "$RUNS" --raw "$RAW" --out "$RUNS" --check --tables
for r in "$RUNS"/tok*/; do
  python -m nig_timenet_torch.workflow.legacy_report "$r" --cost 0.0008
  python -m nig_timenet_torch.workflow.latest_report "$r" --stage test
done
echo "reports written into $RUNS/<run>/"
