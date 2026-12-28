#!/bin/bash
# After the mask fit: build NEW, check its masks, predict validation on GPU 3 (one model, 18 GB cap), score. No test data.
cd "$(dirname "$0")"; S=/volume/DeepCoro/experiments/step3; G=$S/merge_v1; H=$G/mask_head; V=$S/integrated_v19_occluded_v16e2_run1; SIDES=/volume/DeepCoro/experiments/cohorts/curated_v21/side_lookup_v21.parquet; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore
say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $H/queue.log; }
say QUEUED; until [ -f $H/done.txt ]; do sleep 20; done; grep -q TRAIN_DONE $H/done.txt || { say READING_HALT fit; exit 1; }
python3 make_new.py >> $H/make.log 2>&1 || { say READING_HALT make; exit 1; }; say MASKS_FITTED
for p in early rest; do
  for t in 1 2 3; do say START $p; nice -n 10 python3 ../../jepa_v25_diagbags/eval_bags.py $V $G/merge_A_newmasks.pt $G/bags_$p.json $SIDES $G/N_$p cuda:3 >> $H/N_$p.log 2>&1; r=$?; [ $r = 0 ] && break; say RETRY $p $r; sleep 180; done; [ $r = 0 ] || { say READING_HALT $p; exit 1; }; say DONE $p
done
nice -n 5 python3 score_reading.py 2000 >> $H/score.log 2>&1 && say READING_SCORED || say READING_HALT scoring
