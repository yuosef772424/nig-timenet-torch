#!/bin/bash
# Resume of round 19 / 19b after the T4 runtime went down (2026-12-08 about 19:00 UTC): Y365ws8 and Y365s8b side by
# side, eager, artifacts on local disk; then read_night.sh ws8, s8b and s8x4. Finished fold-seeds are skipped. A
# fold-seed interrupted mid-training resumes only at the commit its checkpoint was saved at: when the first try stops
# with "cannot resume ... code_sha: saved='<sha>'", the job is rerun from a worktree at that commit.
# Usage (after colab_ops setup of this branch): run_round19c.sh  (in the background)
source /content/nig_env.sh
R=$(cd "$(dirname "$0")/../../../.." && pwd)
A=$R/docs/audit/2026-12-06-mx-real-4h/readers
D=/content/drive/MyDrive/crypto/nig_timenet_runs
T=/content/drive/MyDrive/crypto_model/torch_artifacts
L=$D/logs_round19
mkdir -p $L /content/cfg /content/art
log() { echo "$* $(date -u +%H:%M)" >> $L/done.txt; }
for a in y365_23_path5 wide365_4h_path5; do
  [ -f /content/art/$a/manifest.json ] || cp -r $T/$a /content/art/$a
done
cfg() {   # cfg NAME ARTIFACT
  python3 - "$R/docs/jobs/modular-rolling-$1.json" "/content/cfg/$1.json" "/content/art/$2" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["config"]
c["train"]["compile"] = None
c["artifact"] = sys.argv[3]
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
}
cfg y365ws8-001 wide365_4h_path5; cfg y365s8b-001 y365_23_path5
run() {   # run REPO_DIR NAME
  NIG_REPO_DIR=$1 python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/$2.json \
    --out $D/modular-rolling-$2/out --max-minutes 900 >> $L/$2_train.log 2>&1
}
train() {   # train NAME: at this checkout, else at the commit the interrupted checkpoint names
  run $R $1; rc=$?
  if [ $rc -ne 0 ]; then
    sha=$(grep -rhoE "code_sha: saved='[0-9a-f]{7,40}'" $L/$1_train.log $D/modular-rolling-$1/out/workers/ 2>/dev/null \
          | tail -1 | grep -oE "[0-9a-f]{7,40}")
    if [ -n "$sha" ]; then
      git -C $R fetch -q origin $sha 2>/dev/null || git -C $R fetch -q --unshallow 2>/dev/null
      [ -d /content/sha-$sha ] || git -C $R worktree add -f /content/sha-$sha $sha --detach > /dev/null
      log "$1 resumes at $sha"
      run /content/sha-$sha $1; rc=$?
    fi
  fi
  log "$1 train exit $rc"
}
(train y365ws8-001; bash $A/read_night.sh ws8 $D/modular-rolling-y365ws8-001/out) &
(train y365s8b-001; bash $A/read_night.sh s8b $D/modular-rolling-y365s8b-001/out
 bash $A/read_night.sh s8x4 $D/modular-rolling-y365s8-001/out $D/modular-rolling-y365s8b-001/out) &
wait
log "round 19c all done"
