#!/bin/bash
# Relaunch the 12-block v2 run (died silently) and two extra 6-block seeds for the ensemble; exit codes go to the logs.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
TC="clip_v2_trainx clip_v2_pilot clip_v2_phys clip_v2_trainy"; TV="train_extra_videos.parquet ../step2/pilot_videos.parquet phys_trainval_videos.parquet train_y_videos.parquet"
COMMON="--groups dist_lad,dist_lcx,pda,posterolateral --train-clips $TC --train-videos $TV --val-clips clip_v2_val --test-clips clip_v2_test --wandb"
(python3 finetune_distal.py $COMMON --train-blocks 12 --lr 1e-5 --device cuda:1 --out ft_v2_b12 > $L/ft_v2_b12.log 2>&1; echo "EXIT $?" >> $L/ft_v2_b12.log) &
(python3 finetune_distal.py $COMMON --train-blocks 6 --seed 1 --device cuda:2 --out ft_v2_b6_s1 > $L/ft_v2_b6_s1.log 2>&1; echo "EXIT $?" >> $L/ft_v2_b6_s1.log) &
(python3 finetune_distal.py $COMMON --train-blocks 6 --seed 2 --device cuda:3 --out ft_v2_b6_s2 > $L/ft_v2_b6_s2.log 2>&1; echo "EXIT $?" >> $L/ft_v2_b6_s2.log) &
wait; echo FTV2X_DONE >> $L/ft_v2_b12.log
