#!/bin/bash
cd /volume/DeepCoro/experiments/nb3_arcade_pilot/seg_train/v5; PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 nice -n 10 python -u names310.py cuda:$1 > names310.log 2>&1; echo "EXIT $?" >> names310.log
