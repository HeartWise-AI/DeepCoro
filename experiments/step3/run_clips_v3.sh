#!/bin/bash
# Crop v3: per-frame tracked boxes (crops.py --track), only for videos that have a v2 crop. Two lanes per GPU on cuda:1-3.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
TOK="val:tok_v1_val test:tok_v1_test trainx:tok_v1_trainx pilot:tok_v1_pilot phys:tok_v1_phys trainy:tok_v1_trainy"
for spec in "1:" "1:--reverse" "2:" "2:--reverse" "3:" "3:--reverse"; do
  g=${spec%%:*}; rev=${spec#*:}; sh=$((g-1))
  bash -c "for s in $TOK; do IFS=: read n t <<< \"\$s\"; \
             until python3 crops.py --videos v3_\${n}_videos.parquet --tok \$t --out clip_v3_\$n --clips-only --track --save-clips dist_lad,dist_lcx,pda,posterolateral --shard $sh --nshards 3 --device cuda:$g $rev; do echo restart; done; done; \
           echo CLIPS3_DONE" > $L/clips3_g${g}${rev:+_rev}.log 2>&1 &
done; wait
