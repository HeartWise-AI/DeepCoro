#!/bin/bash
# After val tokens: cache val, finish phys tokens, resume train-extra (tokens then geometry), fit v2 heads on val.
cd /volume/DeepCoro/experiments/step3
export PYTHONPATH=/volume/DeepCoro PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q VAL_S1_DONE ../step2/logs/tokens_val_s1_retry.log && grep -q VAL_S2_DONE ../step2/logs/tokens_val_s2_retry.log; do sleep 30; done
pgrep -f "tokens[.]py --videos val_videos.parquet" | xargs -r kill   # reverse workers have nothing left
source cpu_limits.sh
python3 cache_tokens.py tok_v1_val val_videos.parquet cache_val.npz
for g in 0 1 2 3; do
  nohup bash -c "until python3 tokens.py --videos phys_trainval_videos.parquet --out tok_v1_phys --maps feats_v1_phys --shard $g --nshards 4 --device cuda:$g; do echo restart; done; echo PHYS_S${g}_DONE; until python3 tokens.py --videos train_extra_videos.parquet --out tok_v1_trainx --shard $g --nshards 4 --device cuda:$g; do echo restart; done; echo TRX_TOK_S${g}_DONE; python3 extract.py --videos train_extra_videos.parquet --out feats_v1_trainx --members 0,1,2 --ckpt-dir ../frozen/v1 --stenosis ../frozen/v1/sten_m0_FPN/best.pt --shard $g --nshards 4 --device cuda:$g; echo TRX_GEO_S${g}_DONE" > ../step2/logs/lane2_g$g.log 2>&1 &
done
python3 fit_heads_v2.py --train-tok cache_val.npz --train-geo feats_v1_val --test-tok cache_test.npz --test-geo feats_v1_test --train-videos val_videos.parquet --test-videos test_videos.parquet --train-splits val --out heads_v2_val > ../step2/logs/heads_v2_val.log 2>&1 &
python3 fit_heads_v2.py --train-tok cache_val.npz --train-geo feats_v1_val --test-tok cache_test.npz --test-geo feats_v1_test --train-videos val_videos.parquet --test-videos test_videos.parquet --train-splits val --segments dist_lad,dist_lcx,dist_rca --maxpool --context --out heads_v2_val_distal_mc > ../step2/logs/heads_v2_val_distal_mc.log 2>&1 &
wait
echo POST_VAL_DONE
