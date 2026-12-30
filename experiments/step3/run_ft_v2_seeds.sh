#!/bin/bash
# Four more 6-block seeds on crop v2 clips (distal LAD/LCX, PDA, posterolateral) to strengthen the ensemble.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
TC="clip_v2_trainx clip_v2_pilot clip_v2_phys clip_v2_trainy"; TV="train_extra_videos.parquet ../step2/pilot_videos.parquet phys_trainval_videos.parquet train_y_videos.parquet"
COMMON="--groups dist_lad,dist_lcx,pda,posterolateral --train-clips $TC --train-videos $TV --val-clips clip_v2_val --test-clips clip_v2_test --train-blocks 6 --wandb"
for s in 3 4 5 6; do g=$((s-3))
  (python3 finetune_distal.py $COMMON --seed $s --device cuda:$g --out ft_v2_b6_s$s > $L/ft_v2_b6_s$s.log 2>&1; echo "EXIT $?" >> $L/ft_v2_b6_s$s.log) &
done; wait; echo SEEDS_DONE >> $L/ft_v2_b6_s3.log
