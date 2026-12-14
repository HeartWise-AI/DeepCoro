#!/bin/bash
cd /volume/DeepCoro/experiments/nb3_arcade_pilot; ts(){ TZ=America/Toronto date '+%F %H:%M ET'; }
until grep -q SEG25VV_DONE chain_seg25vv.log; do sleep 120; done
cd seg_train; python3 eval_25vC_ens.py cuda:2 > eval_25vC_ens.log 2>&1; echo "$(ts) EVALC_DONE exit $?"; head -c 1500 mitb2_25vC_ensemble_vs_refs.json
