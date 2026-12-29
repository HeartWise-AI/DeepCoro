#!/bin/bash
# Label-free test predictions of merged A crops-only on GPU 3. No scoring here.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; O=/volume/DeepCoro/experiments/step3/merge_v1/test_read; say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $O/queue_crops.log; }
for t in 1 2 3; do nice -n 10 python3 eval_test_crops.py check20 cuda:3 >> $O/C_check20.log 2>&1 && break; [ $t = 3 ] && { say CROPS_HALT check20; exit 1; }; done; say CHECK20_OK
for t in 1 2 3 4; do say START; nice -n 10 python3 eval_test_crops.py test cuda:3 >> $O/C_test.log 2>&1 && { say CROPS_PREDICTED; exit 0; }; say RETRY; sleep 60; done; say CROPS_HALT predictions; exit 1
