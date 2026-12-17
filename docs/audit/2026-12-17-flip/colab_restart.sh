# Relaunch every open job of the 2026-12-17 flip / balance-collapse work after a Colab runtime loss (all resume from
# Drive: the rolling checkpoints, the battery and mirror-consistency outputs skip what is done). Run once after
# `colab_ops setup claude/keen-galileo-pw1tkd`, through `colab_ops start "bash <this file>" restart`.
. /content/nig_env.sh
C=/content/nig-timenet-torch; cd $C; export NIG_REPO_DIR=$C
R=/content/drive/MyDrive/crypto/nig_timenet_runs; F=$R/flipdecomp-001; A=docs/audit/2026-12-17-flip; B=docs/audit/2026-12-17-battery
mkdir -p /content/cfg /content/logs
python -c "import json; j=json.load(open('docs/jobs/bc-wf-sr-003.json')); j['config']['train']['epochs']=80; json.dump(j,open('/content/cfg/sr003_e80.json','w'))"
# trainings (one process each)
nohup python -u $A/flip_decomp.py /content/cfg/sr003_e80.json T $F/T80 0,1,2 0,1,2 > /content/logs/T80.log 2>&1 &
nohup python -u $A/flip_decomp.py docs/jobs/bc-wf-src-001.json P $F/C 0,1,2,3,4,5,6 0,1,2 > /content/logs/C.log 2>&1 &
nohup sh -c "python -u $A/flip_decomp.py docs/jobs/bc-wf-sr-003.json P $F/P34 0,1,2 3,4 && python -u $A/flip_decomp.py docs/jobs/bc-wf-src-001.json P $F/C34 0,1,2 3,4" > /content/logs/seeds34.log 2>&1 &
# readers at low priority (CPU-bound): the battery, then the mirror consistency
O=$R/battery_rerun-001
nohup nice -n 19 sh -c "for r in flipdecomp-001/D flipdecomp-001/D80 flipdecomp-001/T80 bc-wf-sr-003/out bc-wf-srs-003/out bc-wf-srm-003/out bc-wf-sa0-003/out flipdecomp-001/P flipdecomp-001/G flipdecomp-001/C; do n=\$(echo \$r | sed 's#/out\$##; s#/#_#'); python -u $B/battery_rerun.py /content/art1 $R/\$r $O/\$n 2>&1 | tail -2; done; python -u $B/battery_flip_real.py /content/art1 $O/flip-real $R/flip-real-001 $R/flip-real-004 $R/flip-real-003 $R/flip-check-002 2>&1 | tail -3" > /content/logs/battery.log 2>&1 &
M=$R/mirror_consistency-001; export PYTHONPATH=$C/$A:$C/$B:$PYTHONPATH
nohup nice -n 19 sh -c "python -u $A/mirror_consistency.py single /content/art1 $M $R/flip-real-001 $R/flip-real-004 $R/flip-real-003 $R/flip-check-002; python -u $A/mirror_consistency.py wf /content/art1 $M $F/P docs/jobs/bc-wf-sr-003.json P --arm P; python -u $A/mirror_consistency.py wf /content/art1 $M $F/D80 /content/cfg/sr003_e80.json D80 --arm D; python -u $A/mirror_consistency.py wf /content/art1 $M $F/T80 /content/cfg/sr003_e80.json T80 --arm T" > /content/logs/mirror.log 2>&1 &
wait
