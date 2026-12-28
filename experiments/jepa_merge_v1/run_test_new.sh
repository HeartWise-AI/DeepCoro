#!/bin/bash
# Label-free test predictions of merged A with new masks, GPU 1. No scoring here.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; O=/volume/DeepCoro/experiments/step3/merge_v1/test_read; say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $O/queue_new.log; }
nice -n 10 python3 eval_test.py N check20 cuda:1 >> $O/N_check20.log 2>&1 || { say NEW_HALT check20; exit 1; }; say CHECK20_OK
for t in 1 2 3; do say START N; nice -n 10 python3 eval_test.py N test cuda:1 >> $O/N_test.log 2>&1 && { say NEW_PREDICTED; exit 0; }; say RETRY N; sleep 120; done; say NEW_HALT predictions
