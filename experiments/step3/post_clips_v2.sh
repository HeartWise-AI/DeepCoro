#!/bin/bash
# After crop v2 (and the v1 all-data runs): fine-tune on v2 clips for distal LAD/LCX + PDA + posterolateral.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
until [ $(cat $L/clips2_g*.log 2>/dev/null | grep -c CLIPS2_DONE) -ge 6 ] && grep -q FTALL_DONE $L/ft_distal_all_b6.log 2>/dev/null; do sleep 120; done
TC="clip_v2_trainx clip_v2_pilot clip_v2_phys clip_v2_trainy"; TV="train_extra_videos.parquet ../step2/pilot_videos.parquet phys_trainval_videos.parquet train_y_videos.parquet"
G=dist_lad,dist_lcx,pda,posterolateral
python3 finetune_distal.py --groups $G --train-clips $TC --train-videos $TV --val-clips clip_v2_val --test-clips clip_v2_test --train-blocks 6 --device cuda:0 --out ft_v2_b6 --wandb > $L/ft_v2_b6.log 2>&1 &
python3 finetune_distal.py --groups $G --train-clips $TC --train-videos $TV --val-clips clip_v2_val --test-clips clip_v2_test --train-blocks 12 --lr 1e-5 --device cuda:1 --out ft_v2_b12 --wandb > $L/ft_v2_b12.log 2>&1 &
wait; echo FTV2_DONE >> $L/ft_v2_b6.log
