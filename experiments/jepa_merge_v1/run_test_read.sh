#!/bin/bash
# The single test read (prereg_test_read.md): both models on GPU 1, label-free cross-check, then one scoring.
cd "$(dirname "$0")"; O=/volume/DeepCoro/experiments/step3/merge_v1/test_read; say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $O/queue.log; }
one() { for t in 1 2 3; do say START $1; nice -n 10 python3 eval_test.py $1 test cuda:1 >> $O/$1_test.log 2>&1 && { say DONE $1; return 0; }; say RETRY $1; sleep 120; done; return 1; }
one A; y=$?; one v19; x=$?  # one at a time: leave memory for the other job on this GPU
[ $x = 0 ] && [ $y = 0 ] || { say TEST_HALT predictions; exit 1; }
python3 -W ignore crosscheck_test.py >> $O/crosscheck.log 2>&1 || { say TEST_HALT crosscheck; exit 1; }
nice -n 5 python3 -W ignore score_test.py test $O/result_test.json 2000 >> $O/score.log 2>&1 && say TEST_SCORED || say TEST_HALT scoring
