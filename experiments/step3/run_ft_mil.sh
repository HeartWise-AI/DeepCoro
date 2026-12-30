#!/bin/bash
# Study-level MIL fine-tuning (finetune_mil.py), warm-started from the crop v2 fine-tuned seeds, on cuda:0-3.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
TC="clip_v2_trainx clip_v2_pilot clip_v2_phys clip_v2_trainy"; TV="train_extra_videos.parquet ../step2/pilot_videos.parquet phys_trainval_videos.parquet train_y_videos.parquet"
COMMON="--train-clips $TC --train-videos $TV --wandb"
run() { python3 finetune_mil.py $COMMON "$@" > $L/$OUT.log 2>&1; echo "EXIT $?" >> $L/$OUT.log; }
OUT=ft_mil_s0 run --init ft_v2_b6/best.pt --seed 0 --device cuda:0 --out ft_mil_s0 &
OUT=ft_mil_s1 run --init ft_v2_b6_s1/best.pt --seed 1 --device cuda:1 --out ft_mil_s1 &
OUT=ft_mil_s2 run --init ft_v2_b6_s2/best.pt --seed 2 --device cuda:2 --out ft_mil_s2 &
OUT=ft_mil_k6 run --init ft_v2_b6_s3/best.pt --seed 3 --k 6 --bs 1 --device cuda:3 --out ft_mil_k6 &
wait; echo MIL_DONE >> $L/ft_mil_s0.log
