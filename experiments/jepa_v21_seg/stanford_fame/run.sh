#!/bin/bash
# Stanford FAME 3 (50 error-enriched cases), descriptive per prereg_v21 amendment 2026-12-15 17:18 ET. GPU via $1.
cd /volume/DeepCoro/experiments/step3/v21_stanford_fame; export CUDA_VISIBLE_DEVICES=$1
ts(){ TZ=America/Toronto date '+%F %T ET'; }; C=/media/data1/models/DeepCoro_Integrated/code_v19
for m in v19:/media/data1/models/DeepCoro_Integrated/v19 ctl_e1:w_ctl_e1; do n=${m%%:*}; w=${m#*:}
  for s in left all; do echo "$(ts) start $n $s" >> logs/run.log
    python $C/inference.py --input inputs_$s.csv --output pred_${n}_$s.csv --device cuda:0 --weights-dir $w >> logs/run_$n.log 2>&1 || echo "$(ts) FAIL $n $s" >> logs/run.log
  done; done; echo "$(ts) FAME_DONE" >> logs/run.log
