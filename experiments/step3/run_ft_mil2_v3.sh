#!/bin/bash
# Two-pass study model on tracked v3 crops, 6 epochs, 4 inits on cuda:0-3 (staggered; retry on startup segfault).
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
run() { for t in 1 2 3; do python3 finetune_mil2.py --wandb --epochs 6 --crops v3 "$@" > $L/$OUT.log 2>&1; e=$?; [ $e -ne 139 ] && break; done; echo "EXIT $e" >> $L/$OUT.log; }
OUT=ft_mil3_a run --init ft_v2_b6_s2/best.pt --seed 21 --device cuda:0 --out ft_mil3_a & sleep 90
OUT=ft_mil3_b run --init ft_v2_b6_s1/best.pt --seed 22 --device cuda:1 --out ft_mil3_b & sleep 90
OUT=ft_mil3_c run --init ft_v2_b6/best.pt --seed 23 --device cuda:2 --out ft_mil3_c & sleep 90
OUT=ft_mil3_d run --init ft_v2_b6_s3/best.pt --seed 24 --device cuda:3 --out ft_mil3_d &
wait; echo V3_DONE >> $L/ft_mil3_a.log
