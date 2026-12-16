#!/bin/bash
# v21 models through code_v21new (v21 src model code + vendored encoder). Parity first: v19.2 with the deployed crop planning
# must reproduce code_v19's predictions. Thresholds file is v19.2's (V21_THRESHOLDS_FROM_V19=1); FAME analysis uses predicted FFR <= .80 only.
cd /volume/DeepCoro/experiments/step3/v21_stanford_fame; export CUDA_VISIBLE_DEVICES=$1 V21_THRESHOLDS_FROM_V19=1
ts(){ TZ=America/Toronto date '+%F %T ET'; }; C=code_v21new
run(){ echo "$(ts) start $1 $3" >> logs/run2.log; python $C/inference.py --input inputs_$3.csv --output pred_$1_$3.csv --device cuda:0 --weights-dir $2 >> logs/run2_$1.log 2>&1 || echo "$(ts) FAIL $1 $3" >> logs/run2.log; }
V21_PATCHED_FILTER=0 V21_SOFT_FALLBACK_TAU=none run parity_v19 /media/data1/models/DeepCoro_Integrated/v19 left
for s in left all; do V21_PATCHED_FILTER=0 V21_SOFT_FALLBACK_TAU=none run ctl_e1 w_ctl_e1 $s; done
for s in left all; do V21_PATCHED_FILTER=1 V21_SOFT_FALLBACK_TAU=0.15 run new_e0 w_new_e0 $s; done
echo "$(ts) FAME2_DONE" >> logs/run2.log
