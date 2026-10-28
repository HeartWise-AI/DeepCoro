#!/bin/bash
# v1 feature queue: after test geometry, per GPU two lanes. Lane A: tokens test -> val -> phys -> pilot. Lane B: geometry val.
cd /volume/DeepCoro/experiments/step3
export PYTHONPATH=/volume/DeepCoro PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "^python3 extract[.]py --videos test_videos" > /dev/null; do sleep 30; done
# Retry test videos that failed geometry (e.g. 1016-px frames) with the padded extractor.
for g in 0 1 2 3; do
  (for set in test:test_videos.parquet:feats_v1_test val:val_videos.parquet:feats_v1_val phys:phys_trainval_videos.parquet:feats_v1_phys pilot:../step2/pilot_videos.parquet:feats_v1_pilot; do
     IFS=: read n f m <<< "$set"
     python3 tokens.py --videos $f --out tok_v1_$n --maps $m --shard $g --nshards 4 --device cuda:$g
   done) > ../step2/logs/tokens_g$g.log 2>&1 &
  (python3 extract.py --videos val_videos.parquet --out feats_v1_val --members 0,1,2 --ckpt-dir ../frozen/v1 --stenosis ../frozen/v1/sten_m0_FPN/best.pt --shard $g --nshards 4 --device cuda:$g) > ../step2/logs/extract_val_g$g.log 2>&1 &
done
wait
echo QUEUE_DONE
