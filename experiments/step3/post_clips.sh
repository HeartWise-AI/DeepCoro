#!/bin/bash
# After distal crop clips: two fine-tuning configs in parallel (last 6 vs 12 ViT blocks trained).
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
until [ $(cat $L/clips_g*.log 2>/dev/null | grep -c CLIPS_DONE) -ge 8 ]; do sleep 60; done
python3 finetune_distal.py --train-blocks 6 --device cuda:0 --out ft_distal_b6 --wandb > $L/ft_distal_b6.log 2>&1 &
python3 finetune_distal.py --train-blocks 12 --lr 1e-5 --device cuda:1 --out ft_distal_b12 --wandb > $L/ft_distal_b12.log 2>&1 &
wait; echo FT_DONE >> $L/ft_distal_b6.log
