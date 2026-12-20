# RW535 (PREREGISTERED.md amendment 1): the four arms on the 535-coin artifact, one seed per fold, folds 0-6.
# After `colab_ops setup claude/confident-brown-7mdxql`:  colab_ops start "bash docs/audit/2026-12-20-relpos-width/colab_run535.sh" rw535
# Resumes finished fold-seeds from Drive after a runtime loss (rerun the same file; never one arm on two runtimes).
. /content/nig_env.sh
C=/content/nig-timenet-torch; cd $C; export NIG_REPO_DIR=$C
F=/content/drive/MyDrive/crypto/nig_timenet_runs/rw535-001; A=docs/audit/2026-12-17-flip
mkdir -p /content/logs
[ -d /content/art535 ] || cp -r /content/drive/MyDrive/preprocessing_output_1_plus_ind /content/art535
for arm in base relpos wide scaled; do
  nohup python -u $A/flip_decomp.py docs/jobs/rw535-$arm-001.json P $F/$arm 0,1,2,3,4,5,6 0 > /content/logs/rw535-$arm.log 2>&1 &
done
wait
