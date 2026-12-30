#!/bin/bash
# Two-pass distal study model on 320 px tracked crops (crop v5), 6 epochs, 4 inits on cuda:0-3. Waits for extraction.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
until [ $(cat $L/clips5_g*.log 2>/dev/null | grep -c CLIPS5_DONE) -ge 6 ]; do sleep 300; done
until [ $(cat $L/clips5x_g0*.log 2>/dev/null | grep -c CLIPS5X_DONE) -ge 2 ]; do sleep 120; done
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
run() { for t in 1 2 3; do python3 finetune_mil2.py --wandb --epochs 6 --crops v5 --crop-res 320 "$@" > $L/$OUT.log 2>&1; e=$?; [ $e -ne 139 ] && break; done; echo "EXIT $e" >> $L/$OUT.log; }
OUT=ft_mil5_a run --init ft_mil3_a/best.pt --seed 51 --device cuda:0 --out ft_mil5_a & sleep 90
OUT=ft_mil5_b run --init ft_mil3_b/best.pt --seed 52 --device cuda:1 --out ft_mil5_b & sleep 90
OUT=ft_mil5_c run --init ft_mil3_c/best.pt --seed 53 --device cuda:2 --out ft_mil5_c & sleep 90
OUT=ft_mil5_d run --init ft_v2_b6_s2/best.pt --seed 54 --device cuda:3 --out ft_mil5_d &
wait; echo V5_DONE >> $L/ft_mil5_a.log
