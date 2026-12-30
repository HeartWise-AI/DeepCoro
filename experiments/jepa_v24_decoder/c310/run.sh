#!/bin/bash
# New teacher (310 approved images) for v24, start = v23 epoch 3: masks, decoder (longW recipe), Gate C, manifest check. GPU $1 (never 0).
cd "$(dirname "$0")"; [ "$1" != 0 ] || exit 1; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 PYTHONFAULTHANDLER=1; D=cuda:$1
nice -n 5 python build.py $D > build.log 2>&1; echo "EXIT $?" >> build.log; grep -q BUILD_DONE build.log || { echo FAILED_BUILD > done.txt; exit 1; }
BRANCH_W=3 nice -n 5 python ../decoder_screen/train_w.py --manifest $PWD/manifest.json --out $PWD/run --device $D --lr 1e-4 --epochs 30 --workers 4 --threads 2 --memory-gb 14 > train.log 2>&1; r=$?; echo "EXIT $r" >> train.log; [ $r = 0 ] || { echo FAILED_TRAIN > done.txt; exit 1; }
nice -n 5 python gate_c.py $D $PWD/run/best.pt > gate.log 2>&1; r=$?; echo "EXIT $r" >> gate.log; [ $r = 0 ] || { echo FAILED_GATE > done.txt; exit 1; }
nice -n 5 python enrich.py > enrich.log 2>&1; r=$?; echo "EXIT $r" >> enrich.log; [ $r = 0 ] && echo ALL_DONE > done.txt || echo FAILED_ENRICH > done.txt
