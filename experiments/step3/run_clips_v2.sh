#!/bin/bash
# Crop v2 (VasoVision gating + mask cleaning, groups incl. PDA / posterolateral) for every set used in fine-tuning.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SETS="val:val_videos.parquet:tok_v1_val test:test_videos.parquet:tok_v1_test trainx:train_extra_videos.parquet:tok_v1_trainx pilot:../step2/pilot_videos.parquet:tok_v1_pilot phys:phys_trainval_videos.parquet:tok_v1_phys trainy:train_y_videos.parquet:tok_v1_trainy"
for spec in "0:" "1:" "2:" "2:--reverse" "3:" "3:--reverse"; do
  g=${spec%%:*}; rev=${spec#*:}; sh=$g
  bash -c "for s in $SETS; do IFS=: read n v t <<< \"\$s\"; \
             until python3 crops.py --videos \$v --tok \$t --out clip_v2_\$n --clips-only --save-clips dist_lad,dist_lcx,pda,posterolateral --shard $sh --nshards 4 --device cuda:$g $rev; do echo restart; done; done; \
           echo CLIPS2_DONE" > $L/clips2_g${g}${rev:+_rev}.log 2>&1 &
done; wait
