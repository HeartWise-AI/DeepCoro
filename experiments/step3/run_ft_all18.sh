#!/bin/bash
# All-segment two-pass study model on crop v4 (18 segment queries), warm start from the v3 distal model (ft_mil3_a).
# Waits for crop v4 extraction (8 lanes). 4 runs on cuda:0-3, staggered, retry on startup segfault.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
until [ $(cat $L/clips4_g*.log 2>/dev/null | grep -c CLIPS4_DONE) -ge 8 ]; do sleep 300; done
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
ALL=prox_rca,mid_rca,dist_rca,pda,posterolateral,left_main,prox_lad,mid_lad,dist_lad,D1,D2,prox_lcx,mid_lcx,dist_lcx,om1,om2,bx,lvp
run() { for t in 1 2 3; do python3 finetune_mil2.py --wandb --crops v4 --groups $ALL --epochs 6 --steps-per-epoch 6000 "$@" > $L/$OUT.log 2>&1; e=$?; [ $e -ne 139 ] && break; done; echo "EXIT $e" >> $L/$OUT.log; }
OUT=ft_all18_a run --init ft_mil3_a/best.pt --seed 31 --device cuda:0 --out ft_all18_a & sleep 90
OUT=ft_all18_b run --init ft_mil3_b/best.pt --seed 32 --device cuda:1 --out ft_all18_b & sleep 90
OUT=ft_all18_c run --init ft_mil3_c/best.pt --seed 33 --device cuda:2 --out ft_all18_c & sleep 90
OUT=ft_all18_d run --init ft_mil3_a/best.pt --seed 34 --lr 2e-5 --device cuda:3 --out ft_all18_d &
wait; echo ALL18_DONE >> $L/ft_all18_a.log
