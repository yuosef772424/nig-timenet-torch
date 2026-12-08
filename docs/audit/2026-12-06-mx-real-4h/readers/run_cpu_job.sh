#!/bin/bash
# Train one job file on a CPU runtime (2026-12-07): device cpu, compile off, the artifact copied to /content, 1 thread
# a process; fold checkpoints to the job's run_dir on Drive, fold rows to its out on Drive (a cut run resumes there).
# Then the conviction-filter reader on the job's out (a two-seed ensemble). Usage: run_cpu_job.sh NAME  (y365c-001)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
export NIG_REPO_DIR=$R
[ "${DEVICE:-cpu}" = cpu ] && export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
L=$D/logs_cpu
mkdir -p $L /content/cfg
cd $R
DEVICE=${DEVICE:-cpu}
python3 - "$1" "$DEVICE" <<'PY'
import json, os, shutil, sys
name, device = sys.argv[1], sys.argv[2]
c = json.load(open(f"docs/jobs/modular-rolling-{name}.json"))["config"]
if device != "cpu":
    json.dump(c, open(f"/content/cfg/{name}.json", "w"), indent=1)
    sys.exit(0)
local = "/content/" + os.path.basename(c["artifact"])
if not os.path.isdir(local):
    shutil.copytree(c["artifact"], local + ".tmp")
    os.rename(local + ".tmp", local)
c["artifact"], c["device"] = local, "cpu"
c["train"]["compile"] = None
json.dump(c, open(f"/content/cfg/{name}.json", "w"), indent=1)
PY
python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$1.json --out $D/modular-rolling-$1/out \
  --max-minutes 600 > $L/$1_train.log 2>&1
echo "$1 train exit $? $(date +%T)" >> $L/done.txt
O=$D/modular-rolling-$1/out
python -W ignore $A/ens_filters.py $O $O > $L/$1_ens_filters.txt 2>&1
echo "$1 read done $(date +%T)" >> $L/done.txt
