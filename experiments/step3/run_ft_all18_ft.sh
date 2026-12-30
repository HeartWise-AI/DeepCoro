#!/bin/bash
# Continue the all-segment model (ft_all18_a) with weak distal/branch segments oversampled; 3 epochs, lower LR.
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
ALL=prox_rca,mid_rca,dist_rca,pda,posterolateral,left_main,prox_lad,mid_lad,dist_lad,D1,D2,prox_lcx,mid_lcx,dist_lcx,om1,om2,bx,lvp
run() { for t in 1 2 3; do python3 finetune_mil2.py --wandb --crops v4 --groups $ALL --init-groups $ALL --init ft_all18_a/best.pt --epochs 3 --steps-per-epoch 6000 --lr 5e-6 "$@" > $L/$OUT.log 2>&1; e=$?; [ $e -ne 139 ] && break; done; echo "EXIT $e" >> $L/$OUT.log; }
OUT=ft_all18w_a run --group-weight dist_lcx:3,posterolateral:3,dist_lad:2,pda:2,D2:2,bx:2 --seed 41 --device cuda:0 --out ft_all18w_a & sleep 90
OUT=ft_all18w_b run --group-weight dist_lcx:4,posterolateral:4,dist_lad:3,pda:2 --seed 42 --device cuda:1 --out ft_all18w_b & sleep 90
OUT=ft_all18w_c run --group-weight dist_lcx:2,posterolateral:2,dist_lad:2,pda:1.5,D2:1.5,om1:1.5,bx:1.5 --seed 43 --device cuda:2 --out ft_all18w_c & sleep 90
OUT=ft_all18w_d run --seed 44 --device cuda:3 --out ft_all18w_d &
wait; echo ALL18W_DONE >> $L/ft_all18w_a.log
