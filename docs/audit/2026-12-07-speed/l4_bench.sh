#!/bin/bash
# The speed plan's L4 bring-up (PLAN.md "Order"): the machine, then the train step under each lever, then N parallel
# bench processes (with and without CUDA MPS) to find the worker count where the GPU saturates.
# Usage (on Colab, after `setup <branch>`): bash docs/audit/2026-12-07-speed/l4_bench.sh ARTIFACT_DIR
# Logs: MyDrive/crypto/nig_timenet_runs/logs_speed_l4/ (summary.txt is the one to read).
set -u
source /content/nig_env.sh
ART=${1:?artifact dir (with path labels K = 5)}
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_speed_l4
mkdir -p "$L"
S=$L/summary.txt
{ echo "== machine"; nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  python -c "import torch; print('torch', torch.__version__)"; } >> "$S" 2>&1

bench() {   # tag, extra args
  PYTHONPATH=$REPO/src timeout 2400 python -u -m nig_timenet_torch.doctor.bench \
    --config "$REPO/docs/jobs/modular-rolling-w2-001.json" --set artifact="$ART" --set run_dir=/content/bench_l4/$1 \
    --out /content/bench_l4/$1 --steps-only --steps 80 "${@:2}" > "$L/bench_$1.log" 2>&1
  echo "$1 | $(grep BENCH "$L/bench_$1.log" | cut -c1-400) $(grep -iE 'error' "$L/bench_$1.log" | tail -1 | cut -c1-200)" >> "$S"
}
echo "== one process" >> "$S"
bench base
bench bf16 --amp bf16
bench compile_loss --compile-loss default
bench compile_loss_bf16 --compile-loss default --amp bf16

# N processes at once (the workers lever): the step time of each while N run together. Throughput = N / step time.
parallel() {   # tag
  local cap=$(( $(free -g | awk '/Mem:/ {print $7}') / 4 ))   # about 4 GB of RAM a process
  for n in 2 4 6 8; do
    [ "$n" -gt "$cap" ] && { echo "$1 n=$n: skipped (RAM for $cap processes)" >> "$S"; continue; }
    for i in $(seq 1 "$n"); do bench "$1_n${n}_$i" --amp bf16 & done
    wait
    echo "$1 n=$n: $(grep -h -oE '"step_ms_data_on_device": [0-9.]+' "$L"/bench_"$1"_n"${n}"_*.log | tr '\n' ' ')" >> "$S"
  done
}
echo "== parallel, no MPS" >> "$S"
parallel plain
if command -v nvidia-cuda-mps-control > /dev/null; then
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps_pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps_log
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  nvidia-cuda-mps-control -d && echo "== parallel, MPS on" >> "$S" && parallel mps
  echo quit | nvidia-cuda-mps-control
else
  echo "== no nvidia-cuda-mps-control on this runtime" >> "$S"
fi
echo "L4 BENCH DONE" >> "$S"
