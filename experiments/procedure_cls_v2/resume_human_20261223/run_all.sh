#!/bin/bash
# GPU 1 only (GPU 3 stays free for the queued teacher comparison). Smoke first.
cd "$(dirname "$0")"; export CUDA_VISIBLE_DEVICES=$1
until grep -q "^DONE" cache.log; do sleep 10; done
for a in BASE NEW; do SMOKE=1 nice -n 10 python3 -W ignore train.py $a 0 || { echo "SMOKE FAILED $a"; exit 1; }; done; echo SMOKE_OK
for j in "BASE 0" "CTL 0" "NEW 0" "NEW 1" "NEW 2" "NEW 3" "NEW 4"; do
  nice -n 10 python3 -W ignore train.py $j || { echo "RUN FAILED $j"; exit 1; }
done
python3 -W ignore score.py && echo ALL_FINISHED || echo "SCORE FAILED"
