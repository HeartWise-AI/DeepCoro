#!/bin/bash
# diag then post on one GPU, resumable; workers share the parts
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; O=/volume/DeepCoro/experiments/step3/release_v26
for m in diag post; do for t in 1 2 3 4; do nice -n 10 python3 run_val.py $m $1 >> $O/${m}_${1/:/}.log 2>&1 && break; sleep 30; done; done; echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') WORKER_END $1" >> $O/queue.log
