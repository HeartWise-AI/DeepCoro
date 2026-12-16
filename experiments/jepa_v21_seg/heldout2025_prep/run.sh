#!/bin/bash
# Usage: run.sh NAME RUN EPOCH DEVICE  (descriptive 2025 held-out row; log + sentinel)
cd /volume/DeepCoro/experiments/step3/v21_heldout2025; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
python predict_heldout.py /volume/DeepCoro/experiments/step3/$2 /volume/DeepCoro/experiments/step3/$2/epoch_0$3.pt $3 heldout2025 out_$1 $4 > log_$1.txt 2>&1
echo "EXIT $1 $? $(TZ=America/Toronto date '+%F %H:%M ET')" >> done.txt
