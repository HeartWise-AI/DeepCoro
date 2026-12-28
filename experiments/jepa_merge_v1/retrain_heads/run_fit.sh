#!/bin/bash
# After all cache parts and the old vs new mask result: fit on GPU 1, then the single validation read. No test data.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; G=/volume/DeepCoro/experiments/step3/merge_v1; O=$G/retrain_heads; say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $O/queue.log; }
until [ "$(ls $O/parts | grep -c '^[0-9]*\.npz$')" = 127 ]; do grep -q "GPU1 CACHE_HALT" $O/queue.log && grep -q "GPU3 CACHE_HALT" $O/queue.log && { say FIT_HALT cache; exit 1; }; sleep 30; done; say CACHE_COMPLETE
for t in 1 2 3 4 5; do nice -n 10 python3 fit.py cuda:1 >> $O/fit.log 2>&1 && break; [ $t = 5 ] && { say FIT_HALT fit; exit 1; }; say RETRY fit; sleep 60; done; say FITTED
until grep -qE "READING_SCORED|READING_HALT" $G/mask_head/queue.log; do sleep 30; done; nice -n 5 python3 score_fit.py 2000 >> $O/score.log 2>&1 && say FIT_SCORED || say FIT_HALT scoring
