#!/bin/bash
# Mask head for merged model A (prereg_mask_head.md). GPU $1, never 0; 8 GB cap, low CPU priority.
cd "$(dirname "$0")"; [ "$1" != 0 ] || exit 1; H=/volume/DeepCoro/experiments/step3/merge_v1/mask_head; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 PYTHONFAULTHANDLER=1 PYTHONDONTWRITEBYTECODE=1; D=cuda:$1; rm -f $H/done.txt
for t in 1 2 3; do nice -n 15 python3 build.py $D > $H/build.log 2>&1; grep -q BUILD_DONE $H/build.log && break; sleep 30; done; grep -q BUILD_DONE $H/build.log || { echo FAILED_BUILD > $H/done.txt; exit 1; }
for t in 1 2 3; do BRANCH_W=3 nice -n 15 python3 /volume/DeepCoro/experiments/step3/v24_prep/decoder_screen/train_w.py --manifest $H/manifest.json --out $H/run --device $D --lr 1e-4 --epochs 30 --workers 4 --threads 2 --memory-gb 8 > $H/train.log 2>&1; r=$?; [ $r = 0 ] && break; sleep 60; done
[ $r = 0 ] && echo TRAIN_DONE > $H/done.txt || echo FAILED_TRAIN > $H/done.txt
