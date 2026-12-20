# RELPOS / WIDE32 (PREREGISTERED.md): four arms side by side on one GPU runtime, one seed per fold, folds 0-6.
# Run once after `colab_ops setup claude/confident-brown-7mdxql` (the branch that holds trunk.attention relative_gqa):
#   colab_ops start "bash docs/audit/2026-12-20-relpos-width/colab_run.sh" rw
# Every job resumes finished fold-seeds from Drive after a runtime loss: rerun the same file (never the same arm on two runtimes).
. /content/nig_env.sh
C=/content/nig-timenet-torch; cd $C; export NIG_REPO_DIR=$C
F=/content/drive/MyDrive/crypto/nig_timenet_runs/rw-001; A=docs/audit/2026-12-17-flip
mkdir -p /content/logs
[ -d /content/art1_h2 ] || python docs/audit/2026-12-18-longhorizon/make_horizon.py /content/art1 /content/art1_h2 2
for arm in base relpos wide scaled; do
  nohup python -u $A/flip_decomp.py docs/jobs/rw-$arm-001.json P $F/$arm 0,1,2,3,4,5,6 0 > /content/logs/rw-$arm.log 2>&1 &
done
wait
