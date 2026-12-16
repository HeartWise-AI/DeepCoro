#!/bin/bash
# v22 per-epoch scorer (prereg_v22 amendment A4). Runs in tmux v22log next to the training run; CPU only.
# Every 5 min: for each finished epoch (epoch_0N_val/val_predictions.parquet) not yet scored, run score_v21.py (val, 500 boots,
# vs v19.2) -> results/epoch_scores/V22_eN.json, then v22_curve.py; appends "EPOCH_SCORED <n> <time ET>" to results/epoch_log.txt.
# Exits after epoch 10 is scored or when the run writes a stop file.
set -u
J=/volume/wt/DeepCoro-jepa-v21/experiments/jepa_v21_seg; V=/volume/wt/DeepCoro-jepa-v21/experiments/jepa_v22_rebuild
RUN=/volume/DeepCoro/experiments/step3/integrated_v22_run1; mkdir -p $V/results/epoch_scores
while true; do
  for e in 0 1 2 3 4 5 6 7 8 9; do
    P=$RUN/$(printf 'epoch_%02d_val' $e)/val_predictions.parquet; O=$V/results/epoch_scores/V22_e$e.json
    if [ -f "$P" ] && [ ! -f "$O" ]; then
      sleep 60  # let the trainer finish writing the epoch's manifest
      ( cd $J && python score_v21.py --split val --boot 500 --out $O.tmp v19 V22_e$e > $V/results/epoch_scores/V22_e$e.log 2>&1 ) && mv $O.tmp $O
      if [ -f "$O" ]; then python $V/v22_curve.py > /dev/null 2>&1; echo "EPOCH_SCORED $((e+1)) $(TZ=America/Toronto date '+%F %H:%M ET')" >> $V/results/epoch_log.txt
      else echo "EPOCH_SCORE_FAILED $((e+1)) $(TZ=America/Toronto date '+%F %H:%M ET')" >> $V/results/epoch_log.txt; fi
    fi
  done
  [ -f $V/results/epoch_scores/V22_e9.json ] && { echo "ALL_EPOCHS_SCORED $(TZ=America/Toronto date '+%F %H:%M ET')" >> $V/results/epoch_log.txt; exit 0; }
  [ -f $RUN/STOPPED ] && exit 0
  sleep 300
done
