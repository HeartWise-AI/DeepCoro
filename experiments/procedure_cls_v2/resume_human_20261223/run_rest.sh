#!/bin/bash
# Folds 2-4 after a one-off segfault in fold 1 (rerun OK, same settings). One retry only for a crash signal (139).
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=$1
for f in 2 3 4; do for t in 1 2; do nice -n 10 python3 -X faulthandler -W ignore train.py NEW $f; r=$?; [ $r -eq 0 ] && break; echo "EXIT $r fold $f try $t"; [ $r -ne 139 ] && { echo RUN_FAILED; exit 1; }; done; [ $r -ne 0 ] && { echo RUN_FAILED; exit 1; }; done
python3 -W ignore score.py && echo ALL_FINISHED || echo SCORE_FAILED
