#!/bin/bash
# Extra crop v5 lanes on cuda:0: walks the training sets in reverse order (the cuda:1-3 lanes start from val/test);
# .started markers keep lanes from duplicating work.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
TOK="trainy:tok_v1_trainy phys:tok_v1_phys pilot:tok_v1_pilot trainx:tok_v1_trainx"
for rev in "" "--reverse"; do
  bash -c "for s in $TOK; do IFS=: read n t <<< \"\$s\"; \
             python3 crops.py --videos v3_\${n}_videos.parquet --tok \$t --out clip_v5_\$n --clips-only --track --out-res 320 --save-clips dist_lad,dist_lcx,pda,posterolateral --device cuda:0 $rev; done; \
           echo CLIPS5X_DONE" > $L/clips5x_g0${rev:+_rev}.log 2>&1 &
done; wait
