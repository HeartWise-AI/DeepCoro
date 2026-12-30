#!/bin/bash
# After val/test crops: crop tokens for the physiology training studies (phys + pilot sets).
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ $(cat $L/crops_g*.log | grep -c CROP_DONE) -ge 8 ]; do sleep 60; done
for g in 0 1 2 3; do for rev in "" "--reverse"; do
  bash -c "python3 crops.py --videos phys_trainval_videos.parquet --tok tok_v1_phys --out crop_v1_phys --shard $g --nshards 4 --device cuda:$g $rev; \
           python3 crops.py --videos ../step2/pilot_videos.parquet --tok tok_v1_pilot --out crop_v1_pilot --shard $g --nshards 4 --device cuda:$g $rev; \
           echo PCROP_DONE" > $L/pcrops_g${g}${rev:+_rev}.log 2>&1 &
done; done; wait
