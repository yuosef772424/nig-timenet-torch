#!/usr/bin/env bash
# Round DIRECTW on one GPU: wide_round.sh ROOT OUT   (run in the repository, environment loaded; resumes)
# step 1 (known answers), its registered gate (depth 1 recovers 0.40 of L on both seeds), then step 2 (real labels)
set -eu
root=$1 out=$2
run() { python -u -W ignore lab/direct/wide_direct.py "$root" "$out" "$@"; }
run --ridge
run --ridge --plant L --strength 0.05 --quarters 1
run --plant L --strength 0.05 --quarters 1 --seeds 0,1
python - "$out" <<'PY'
import json, sys
from pathlib import Path
got = [json.loads((Path(sys.argv[1]) / f"D1_s{s}_L0.05/2024Q3.json").read_text())["planted_ic"] for s in (0, 1)]
print("GATE step 1, depth 1 on L:", got)
sys.exit(0 if min(got) >= 0.40 else "the runner is broken: step 2 does not start")
PY
run &
real=$!
for a in 0.05 0.1 0.2; do run --plant N --strength $a --quarters 1 --seeds 0,1; done
wait $real
