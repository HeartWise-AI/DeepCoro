#!/bin/bash
# export (tmux mhiexport) -> coronary filter (production ensemble, >=1000 px) -> NB3 labelling (cap $300). Log chain_mhi.log.
cd /volume/DeepCoro/experiments/nb3_mhi; V=/media/data1/datasets/DeepCoro/mhi_keyframes_nb3/v1; ts(){ TZ=America/Toronto date '+%F %H:%M ET'; }
until grep -q "^frames " export.log; do sleep 60; done; echo "$(ts) export: $(tail -1 export.log)"
[ -f $V/keep.csv ] || OMP_NUM_THREADS=16 python3 filter_frames.py $V 1000 2>&1 | grep -v -i warn | tail -1
echo "$(ts) filter done"; python3 label_mhi.py >> label_mhi.log 2>&1; echo "$(ts) labelling: $(tail -1 label_mhi.log)"
