#!/bin/bash
# TOKLM-V3 arms (README "TOKLM-V3") and the TOKLM dense rerun. At most two of these at a time beside any other GPU job:
# five processes on the L4 at 18:58 made the driver kill the contexts (Xid 109, CTX SWITCH TIMEOUT). Output on Drive.
. /content/nig_env.sh
cd "$(dirname "$0")"
L=/content/drive/MyDrive/crypto/nig_timenet_runs/logs_lab; mkdir -p $L
python -W ignore -c "
import glob, os, toklm, toklm_v3
for p in sorted(glob.glob(toklm_v3.ALL_RAW + '/*')):
    toklm.phase_returns(p, toklm_v3.PHASES_ALL.replace('all', os.path.basename(p)))
print('caches built')" > $L/toklm3_cache.txt 2>&1
python -W ignore toklm_v3.py --width scaling --note "TOKLM-V3 scaling width" > $L/toklm3_scale.txt 2>&1 &
python -W ignore toklm_v3.py --note "TOKLM-V3" > $L/toklm3_v3.txt 2>&1
wait
python -W ignore toklm_v3.py --no-mtp --note "TOKLM-V3 no MTP" > $L/toklm3_nomtp.txt 2>&1 &
python -W ignore toklm.py --dense --note "TOKLM dense control (rerun after Xid 109)" > $L/toklm_dense.txt 2>&1
wait
cp trials.csv $L/
echo "toklm3 done $(date -u +%H:%M)" >> $L/toklm3_v3.txt
