#!/bin/bash
# After crop tokens for val and test: fit distal heads with and without crops.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
until [ $(cat $L/crops_g*.log | grep -c CROP_DONE) -ge 8 ]; do sleep 60; done
source cpu_limits.sh
python3 fit_crops.py --train-tok cache_val.npz --train-geo feats_v1_val --train-crop crop_v1_val --train-videos val_videos.parquet \
  --test-tok cache_test.npz --test-geo feats_v1_test --test-crop crop_v1_test --test-videos test_videos.parquet --out crops_heads_val > $L/crops_heads_val.log 2>&1
echo FITCROPS_DONE >> $L/crops_heads_val.log
