#!/bin/bash
# Reader-study predictions of A, N, v24 on GPU 1, then resume the label-free test predictions of N.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; umask 077; O=/volume/DeepCoro/experiments/step3/reader_study_v1/daily/ondemand/models_20261228; mkdir -p $O; say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $O/queue.log; }
ok=1; for m in A N v24; do for k in check20 readers; do nice -n 10 python3 eval_readers.py $m $k cuda:1 >> $O/$m.log 2>&1 && say DONE $m $k || { say FAIL $m $k; ok=0; break; }; done; done; [ $ok = 1 ] && say READERS_PREDICTED || say READERS_HALT
exec ./run_test_new.sh
