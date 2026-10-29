#!/bin/bash
# Two-pass study-level model (finetune_mil2.py): full-view + crop instances, cuda:1-3, staggered starts.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
run() { python3 finetune_mil2.py --wandb "$@" > $L/$OUT.log 2>&1; echo "EXIT $?" >> $L/$OUT.log; }
OUT=ft_mil2_a run --init ft_v2_b6_s1/best.pt --seed 0 --device cuda:1 --out ft_mil2_a & sleep 90
OUT=ft_mil2_b run --init ft_v2_b6_s2/best.pt --seed 1 --device cuda:2 --out ft_mil2_b & sleep 90
OUT=ft_mil2_c run --init ft_v2_b6_s1/best.pt --seed 2 --lr 2e-5 --device cuda:3 --out ft_mil2_c &
wait; echo MIL2_DONE >> $L/ft_mil2_a.log
