#!/bin/bash
# Per-epoch scorer for v24 and its control (prereg_v24 section 4). Usage: epoch_logger_v24.sh v24|ctl. tmux v24log / ctllog, CPU only, validation only.
# Every 5 min: each finished epoch not yet scored -> score_v21.py (val, 500 boots, vs v19.2) -> results/epoch_scores/{V24,CTL}_eN.json + a line in results/epoch_log.txt.
# Exits after epoch 4 is scored or when the run folder holds STOPPED.
set -u
E=/volume/wt/DeepCoro-jepa-v21/experiments; C=$E/jepa_v22_rebuild/results/epoch_scores; L=$E/jepa_v24_decoder/results/epoch_log.txt; mkdir -p "$(dirname $L)"
case "$1" in v24) N=V24; R=v24;; ctl) N=CTL; R=v24v25_ctl;; *) exit 1;; esac; RUN=/volume/DeepCoro/experiments/step3/integrated_${R}_run1
while true; do
  for e in 0 1 2 3; do
    O=$C/${N}_e$e.json
    if [ -f "$RUN/$(printf 'epoch_%02d_val' $e)/val_predictions.parquet" ] && [ ! -f "$O" ]; then
      sleep 60  # let the trainer finish writing the epoch's manifest
      ( cd $E/jepa_v21_seg && nice -n 10 python score_v21.py --split val --boot 500 --out $O.tmp v19 ${N}_e$e > $C/${N}_e$e.log 2>&1 ) && mv $O.tmp $O
      [ -f "$O" ] && S=EPOCH_SCORED || S=EPOCH_SCORE_FAILED; echo "$S $N $((e+1)) $(TZ=America/Toronto date '+%F %H:%M ET')" >> $L
    fi
  done
  [ -f $C/${N}_e3.json ] && { echo "ALL_EPOCHS_SCORED $N $(TZ=America/Toronto date '+%F %H:%M ET')" >> $L; exit 0; }
  [ -f $RUN/STOPPED ] && exit 0
  sleep 300
done
