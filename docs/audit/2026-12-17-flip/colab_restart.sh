# Relaunch the OPEN jobs of 2026-12-18 after a Colab runtime loss (all resume from Drive: the rolling checkpoints;
# a finished fold-seed is re-read, not retrained). Run once after `colab_ops setup claude/keen-galileo-pw1tkd`, through
# `colab_ops start "bash <this file>" restart`. With TWO runtimes, split the lines (never run one job on both:
# they would write the same Drive folder).
. /content/nig_env.sh
C=/content/nig-timenet-torch; cd $C; export NIG_REPO_DIR=$C
F=/content/drive/MyDrive/crypto/nig_timenet_runs/flipdecomp-001; A=docs/audit/2026-12-17-flip
mkdir -p /content/logs
# XSCENTER folds 3-6 (a check after the adopted decision on folds 0-2)
nohup python -u $A/flip_decomp.py docs/jobs/bc-wf-src-001.json P $F/C 0,1,2,3,4,5,6 0,1,2 > /content/logs/C.log 2>&1 &
# CAUSALLAST confirmation on folds 3-6 (pre-registration amendment 2)
nohup python -u $A/flip_decomp.py docs/jobs/bc-wf-srl-001.json P $F/L 3,4,5,6 0,1,2 > /content/logs/L36.log 2>&1 &
# LC = causal_last + xs_center, folds 0-2
nohup python -u $A/flip_decomp.py docs/jobs/bc-wf-srlc-001.json P $F/LC 0,1,2 0,1,2 > /content/logs/LC.log 2>&1 &
# LONGHORIZON (the artifacts are local to a runtime: rebuild them first)
python docs/audit/2026-12-18-longhorizon/make_horizon.py /content/art1 /content/art1_h6 6 || true
python docs/audit/2026-12-18-longhorizon/make_horizon.py /content/art1 /content/art1_h24 24 || true
nohup python -u $A/flip_decomp.py docs/jobs/bc-wf-src-h6-001.json P $F/H6 0,1,2 0,1,2 > /content/logs/H6.log 2>&1 &
nohup python -u $A/flip_decomp.py docs/jobs/bc-wf-src-h24-001.json P $F/H24 0,1,2 0,1,2 > /content/logs/H24.log 2>&1 &
wait
