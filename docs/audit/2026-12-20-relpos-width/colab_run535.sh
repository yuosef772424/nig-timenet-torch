# RW535 (PREREGISTERED.md amendment 1): the four arms on the 535-coin artifact, one seed per fold, folds 0-6.
# Runner: the standard `jobs.rolling` entry, NOT flip_decomp.py (its mirror reader needs the 18 feature names of art1; this
# artifact has 7 channels: the first attempt died after fold 0 with "the artifact has no features ['RSI_14', ...]").
# fold_reports.py needs only the test tables, which the standard entry writes.
# After `colab_ops setup claude/confident-brown-7mdxql`:  colab_ops start "bash docs/audit/2026-12-20-relpos-width/colab_run535.sh" rw535
# Resumes finished fold-seeds from Drive (the ckpt folder is the one flip_decomp used, so fold 0 is kept).
. /content/nig_env.sh
C=/content/nig-timenet-torch; cd $C; export NIG_REPO_DIR=$C
F=/content/drive/MyDrive/crypto/nig_timenet_runs/rw535-001
mkdir -p /content/logs /content/cfg
[ -d /content/art535 ] || cp -r /content/drive/MyDrive/preprocessing_output_1_plus_ind /content/art535
for arm in base relpos wide scaled; do
  python - <<PY
import json
c = json.load(open("docs/jobs/rw535-$arm-001.json"))["config"]
c["run_dir"] = "$F/$arm/ckpt"
c["workers"] = 1
json.dump(c, open("/content/cfg/rw535-$arm.json", "w"))
PY
  nohup python -u -m nig_timenet_torch.jobs.rolling --config /content/cfg/rw535-$arm.json --out $F/$arm --max-minutes 600 \
    > /content/logs/rw535-$arm.log 2>&1 &
done
wait
