#!/bin/bash
# Wait for the train-extra token cache and geometry shards, then fit heads on val + train-extra.
cd /volume/DeepCoro/experiments/step3
L=../step2/logs
until [ -f cache_trainx.npz ] && [ $(cat $L/lane2_g*.log | grep -c TRX_GEO_S) -ge 4 ]; do sleep 60; done
source cpu_limits.sh
python3 fit_heads_v2.py --train-tok cache_val.npz cache_trainx.npz --train-geo feats_v1_val feats_v1_trainx \
  --test-tok cache_test.npz --test-geo feats_v1_test --train-videos val_videos.parquet train_extra_videos.parquet \
  --test-videos test_videos.parquet --train-splits val,train --out heads_v2_valtrx > $L/heads_v2_valtrx.log 2>&1
python3 compare_clip.py heads_v2_valtrx val+trainx >> $L/heads_v2_valtrx.log 2>&1
echo VALTRX_DONE >> $L/heads_v2_valtrx.log
