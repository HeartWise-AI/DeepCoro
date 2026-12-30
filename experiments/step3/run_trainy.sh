#!/bin/bash
# More distal training data: clips for pilot + phys (tokens exist), tokens then clips for train_y.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for g in 0 1 2 3; do for rev in "" "--reverse"; do
  bash -c "until python3 crops.py --videos ../step2/pilot_videos.parquet --tok tok_v1_pilot --out clip_v1_pilot --save-clips dist_lad,dist_lcx --shard $g --nshards 4 --device cuda:$g $rev; do echo restart; done; \
           until python3 crops.py --videos phys_trainval_videos.parquet --tok tok_v1_phys --out clip_v1_phys --save-clips dist_lad,dist_lcx --shard $g --nshards 4 --device cuda:$g $rev; do echo restart; done; \
           until python3 tokens.py --videos train_y_videos.parquet --out tok_v1_trainy --shard $g --nshards 4 --device cuda:$g $rev; do echo restart; done; \
           until python3 crops.py --videos train_y_videos.parquet --tok tok_v1_trainy --out clip_v1_trainy --save-clips dist_lad,dist_lcx --shard $g --nshards 4 --device cuda:$g $rev; do echo restart; done; \
           echo TRY_DONE" > $L/trainy_g${g}${rev:+_rev}.log 2>&1 &
done; done; wait
