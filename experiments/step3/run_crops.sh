#!/bin/bash
# Distal/LAD crop tokens for val then test: two workers per GPU (forward + reverse over the same shard).
cd /volume/DeepCoro/experiments/step3
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for g in 0 1 2 3; do for rev in "" "--reverse"; do
  nohup bash -c "python3 crops.py --videos val_videos.parquet --tok tok_v1_val --out crop_v1_val --shard $g --nshards 4 --device cuda:$g $rev; \
                 python3 crops.py --videos test_videos.parquet --tok tok_v1_test --out crop_v1_test --shard $g --nshards 4 --device cuda:$g $rev; \
                 echo CROP_DONE" > ../step2/logs/crops_g${g}${rev:+_rev}.log 2>&1 &
done; done
