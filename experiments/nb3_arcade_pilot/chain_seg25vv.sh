#!/bin/bash
# 2026-12-13 ET (Robert: "yes let's do it ... go"): arms B (NB3 names + vessel-presence) and C (NB3 vessel-presence only), seed 0, in parallel on cuda:2.
# Pre-registered: winner among A/B/C = best ARCADE VAL macro (seed 0); winner gets seeds 1,2 (A already runs 3 seeds in chain_seg25v.sh).
cd /volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train; ts(){ TZ=America/Toronto date '+%F %H:%M ET'; }
for A in B C; do OMP_NUM_THREADS=6 python3 train_seg25vv.py 0 cuda:2 $A > mitb2_25v${A}_seed0.log 2>&1 & done; wait; echo "$(ts) B,C seed 0 done"
until [ -f mitb2_25v_seed0/test_result.json ]; do sleep 120; done
W=$(python3 -c "
import json; r={a:json.load(open(f'mitb2_25v{x}_seed0/test_result.json'))['best_val_macro'] for a,x in (('A',''),('B','B'),('C','C'))}; print(max(r,key=r.get)); print(r, file=open('arm_select_seed0.txt','w'))"); echo "$(ts) seed-0 VAL: $(cat arm_select_seed0.txt) -> winner $W"
[ "$W" = A ] && { echo "$(ts) A wins: its seeds 1,2 already in chain_seg25v.sh"; exit 0; }
for S in 1 2; do OMP_NUM_THREADS=8 python3 train_seg25vv.py $S cuda:2 $W > mitb2_25v${W}_seed$S.log 2>&1; echo "$(ts) $W seed $S exit $?"; done; echo "$(ts) SEG25VV_DONE winner $W"
