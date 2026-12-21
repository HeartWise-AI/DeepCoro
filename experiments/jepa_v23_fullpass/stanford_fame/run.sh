#!/bin/bash
# Stanford FAME 3 (50 error-enriched cases, descriptive): v22 epoch 4 and v23 epochs through code_v21new (patched filter, soft fallback .15,
# v19.2 thresholds), same as v21 NEW in ../v21_stanford_fame/run2.sh. GPU via $1.
cd /volume/DeepCoro/experiments/step3/v23_stanford_fame; export CUDA_VISIBLE_DEVICES=$1 V21_THRESHOLDS_FROM_V19=1 V21_PATCHED_FILTER=1 V21_SOFT_FALLBACK_TAU=0.15
ts(){ TZ=America/Toronto date '+%F %T ET'; }
for m in ${MODELS_TO_RUN:-v22_e3 v23_e0 v23_e1 v23_e2 v23_e3}; do for s in left all; do echo "$(ts) start $m $s" >> logs/run.log
  python code_v21new/inference.py --input inputs_$s.csv --output pred_${m}_$s.csv --device cuda:0 --weights-dir w_$m >> logs/run_$m.log 2>&1 || echo "$(ts) FAIL $m $s" >> logs/run.log
done; done; echo "$(ts) FAME_DONE" >> logs/run.log
