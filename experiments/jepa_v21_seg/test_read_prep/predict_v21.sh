#!/bin/bash
# v21 locked-model curated TEST predictions, read once (prereg_v21 section 4; TEST_READ_PLAN.md). Usage: predict_v21.sh ARM DEVICE
set -euo pipefail
S=/volume/DeepCoro/experiments/step3; A=${1:?arm}; D=${2:?device}; P=$S/integrated_final_eval_protocol_v21/protocol_$A; O=$S/integrated_v21_${A}_curated_test_eval_v1
export PYTHONPATH=$S PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $S
for attempt in 1 2 3; do
  if [ -f $O/predictions/manifest.json ] && python -c "import json,sys;sys.exit(0 if json.load(open('$O/predictions/manifest.json')).get('state')=='complete' else 1)"; then break; fi
  python $P/source/infer_integrated_frozen_bags.py predict --protocol $P/protocol.json --selection-lock $O/validation_selection.json --out $O/predictions --device $D --workers 4 >> $O/predict.log 2>&1 && break
  echo "predict attempt $attempt failed" >> $O/predict.log; sleep 30
done
python -c "import json,sys;sys.exit(0 if json.load(open('$O/predictions/manifest.json'))['state']=='complete' else 'inference incomplete')"
echo "PREDICT_DONE $(TZ=America/Toronto date '+%F %H:%M ET')" >> $O/predict.log
