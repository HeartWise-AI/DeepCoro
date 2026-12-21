#!/bin/bash
# prereg_v24 stage A chain (2026-12-19 ET): wait export -> keep filter (CPU) -> side/dominance (cuda:2, small, next to v23) -> NB3 one run, cap $330
# (+ retry, $15) -> clean (FLOOR 64, same rules as labels_clean_v4) -> STAGEA_LABELS_DONE. Gate A (QC sheet + review) is done after, by hand.
set -u; P=/volume/DeepCoro/experiments; D=/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v3; L=$P/nb3_arcade_pilot/chain_mhiv3.log
ts(){ TZ=America/Toronto date '+%F %T ET'; }
until grep -q EXPORT_DONE $P/nb3_mhi/export_v3.log; do sleep 60; done; echo "$(ts) export done: $(ls $D/frames | wc -l) frames" >> $L
cd $P/nb3_mhi && python filter_frames.py $D >> $L 2>&1 || { echo "$(ts) FILTER_FAILED" >> $L; exit 1; }
cd $P/nb3_arcade_pilot && CUDA_VISIBLE_DEVICES=2 python mhi_view_v3.py >> $L 2>&1 || { echo "$(ts) VIEW_FAILED" >> $L; exit 1; }
echo "$(ts) NB3 start" >> $L; python run25_mhi_v3.py 330 >> $L 2>&1; rc=$?
[ $rc -eq 3 ] && { echo "$(ts) NB3_BILLING_403" >> $L; exit 3; }
python run25_mhi_v3.py 15 retry >> $L 2>&1
python clean_mhi_v4_v3.py write 64 >> $L 2>&1 || { echo "$(ts) CLEAN_FAILED" >> $L; exit 1; }
echo "$(ts) STAGEA_LABELS_DONE" >> $L
