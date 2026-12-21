#!/bin/bash
# Crop v4: tracked crops (crops.py --track) for all 18 report segments, every video with tokens. Waits for the v3
# training runs, then two lanes per GPU on cuda:0-3.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
until grep -q V3_DONE $L/ft_mil3_a.log 2>/dev/null; do sleep 120; done
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
ALL=prox_rca,mid_rca,dist_rca,pda,posterolateral,left_main,prox_lad,mid_lad,dist_lad,D1,D2,prox_lcx,mid_lcx,dist_lcx,om1,om2,bx,lvp
SETS="val:val_videos.parquet:tok_v1_val test:test_videos.parquet:tok_v1_test trainx:train_extra_videos.parquet:tok_v1_trainx pilot:../step2/pilot_videos.parquet:tok_v1_pilot phys:phys_trainval_videos.parquet:tok_v1_phys trainy:train_y_videos.parquet:tok_v1_trainy"
for spec in "0:" "0:--reverse" "1:" "1:--reverse" "2:" "2:--reverse" "3:" "3:--reverse"; do
  g=${spec%%:*}; rev=${spec#*:}
  bash -c "for s in $SETS; do IFS=: read n v t <<< \"\$s\"; \
             until python3 crops.py --videos \$v --tok \$t --out clip_v4_\$n --clips-only --track --save-clips $ALL --shard $g --nshards 4 --device cuda:$g $rev; do echo restart; done; done; \
           echo CLIPS4_DONE" > $L/clips4_g${g}${rev:+_rev}.log 2>&1 &
done; wait
