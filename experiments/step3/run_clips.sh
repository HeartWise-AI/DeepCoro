#!/bin/bash
# Distal crop clips for fine-tuning (train-extra = training, val = selection, test = final), after the physiology crops.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until [ $(cat $L/pcrops_g*.log 2>/dev/null | grep -c PCROP_DONE) -ge 8 ]; do sleep 60; done
for g in 0 1 2 3; do for rev in "" "--reverse"; do
  bash -c "for s in trainx val test; do v=\${s}_videos.parquet; [ \$s = trainx ] && v=train_extra_videos.parquet; \
           until python3 crops.py --videos \$v --tok tok_v1_\$s --out clip_v1_\$s --save-clips dist_lad,dist_lcx --shard $g --nshards 4 --device cuda:$g $rev; do echo restart; done; done; \
           echo CLIPS_DONE" > $L/clips_g${g}${rev:+_rev}.log 2>&1 &
done; done; wait
