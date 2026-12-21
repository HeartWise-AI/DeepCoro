#!/bin/bash
# 2026-12-13 ET, Robert: finish run 2 (two-run consensus for ARCADE train; new batches one run). Finish r1 + retry overflows -> label check -> MiT-B2 x3 seeds on 25-class view
# labels (two-run consensus, cuda:2) -> ensemble vs production frozen/v1 and current best mitb2_26c (v2 OM-fix comparator added when it exists).
cd /volume/DeepCoro/experiments/nb3_arcade_pilot; ts(){ TZ=America/Toronto date '+%F %H:%M ET'; }
python3 run25.py train_view 9 0,1 >> run25.log 2>&1; echo "$(ts) run 2 finished: $(tail -1 run25.log)"; grep -l "input token count exceeds" out25_view/train/*.json | xargs -r rm; python3 run25.py train_view 3 0,1 >> run25.log 2>&1; echo "$(ts) retry done: $(tail -1 run25.log); r0 png $(ls out25_view/train/*_r0.png | wc -l), r1 png $(ls out25_view/train/*_r1.png | wc -l) of 998"
python3 check25_train.py > out25_view/train_check.log 2>&1; echo "$(ts) label check done"; head -c 700 out25_view/train_check.json; echo
cd seg_train; for S in 0 1 2; do [ -f mitb2_25v_seed$S/test_result.json ] && continue; echo "$(ts) start seed $S"; OMP_NUM_THREADS=8 python3 train_seg25v.py $S cuda:2 > mitb2_25v_seed$S.log 2>&1; echo "$(ts) seed $S exit $?"; grep RESULT mitb2_25v_seed$S.log | cut -c1-250; done
python3 eval_25v_ens.py > eval_25v_ens.log 2>&1; echo "$(ts) SEG25V_DONE exit $?"; head -c 900 mitb2_25v_ensemble_vs_frozen_and_26c.json
