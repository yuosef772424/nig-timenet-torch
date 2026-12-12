#!/bin/bash
# TOKLM-V3 arms (README "TOKLM-V3"), in parallel on the GPU after the caches are built. Output on Drive.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab; mkdir -p $L
python -W ignore -c "
import glob, os, toklm, toklm_v3
for p in sorted(glob.glob(toklm_v3.ALL_RAW + '/*')):
    toklm.phase_returns(p, toklm_v3.PHASES_ALL.replace('all', os.path.basename(p)))
print('caches built')" > $L/toklm3_cache.txt 2>&1
python -W ignore toklm_v3.py --note "TOKLM-V3" > $L/toklm3_v3.txt 2>&1 &
python -W ignore toklm_v3.py --no-mtp --note "TOKLM-V3 no MTP" > $L/toklm3_nomtp.txt 2>&1 &
python -W ignore toklm_v3.py --width scaling --note "TOKLM-V3 scaling width" > $L/toklm3_scale.txt 2>&1 &
wait
cp trials.csv $L/
echo "toklm3 done $(date -u +%H:%M)" >> $L/toklm3_v3.txt
