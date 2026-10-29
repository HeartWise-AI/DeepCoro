#!/bin/bash
# Two-pass study model, longer schedule (6 epochs): val r was still rising at epoch 3 in run_ft_mil2.sh.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
run() { python3 finetune_mil2.py --wandb --epochs 6 "$@" > $L/$OUT.log 2>&1; echo "EXIT $?" >> $L/$OUT.log; }
OUT=ft_mil2_l0 run --init ft_v2_b6_s1/best.pt --seed 10 --device cuda:0 --out ft_mil2_l0 & sleep 90
OUT=ft_mil2_l1 run --init ft_v2_b6_s2/best.pt --seed 11 --device cuda:1 --out ft_mil2_l1 & sleep 90
OUT=ft_mil2_l2 run --init ft_v2_b6/best.pt --seed 12 --device cuda:2 --out ft_mil2_l2 & sleep 90
OUT=ft_mil2_l3 run --init ft_v2_b6_s1/best.pt --seed 13 --lr 2e-5 --device cuda:3 --out ft_mil2_l3 &
wait; echo LONG_DONE >> $L/ft_mil2_l0.log
