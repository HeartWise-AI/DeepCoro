#!/bin/bash
# After the extra clips: retrain distal fine-tuning on all train clips, two configs (ensembled later).
cd /volume/DeepCoro/experiments/step3; L=../step2/logs
export PYTHONPATH=/volume/DeepCoro:/volume/EchoJEPA PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4
until [ $(cat $L/trainy_g*.log 2>/dev/null | grep -c TRY_DONE) -ge 8 ]; do sleep 60; done
TC="clip_v1_trainx clip_v1_pilot clip_v1_phys clip_v1_trainy"; TV="train_extra_videos.parquet ../step2/pilot_videos.parquet phys_trainval_videos.parquet train_y_videos.parquet"
python3 finetune_distal.py --train-clips $TC --train-videos $TV --train-blocks 6 --device cuda:0 --out ft_distal_all_b6 --wandb > $L/ft_distal_all_b6.log 2>&1 &
python3 finetune_distal.py --train-clips $TC --train-videos $TV --train-blocks 12 --lr 1e-5 --device cuda:1 --out ft_distal_all_b12 --wandb > $L/ft_distal_all_b12.log 2>&1 &
wait; echo FTALL_DONE >> $L/ft_distal_all_b6.log
