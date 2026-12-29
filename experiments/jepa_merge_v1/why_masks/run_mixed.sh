#!/bin/bash
# Mixed masks, all 4,647 validation studies. GPU 3 after the retraining data are saved, GPU 1 after the retraining is scored; then the scoring. No test data.
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; O=/volume/DeepCoro/experiments/step3/merge_v1/why_masks; Q=/volume/DeepCoro/experiments/step3/merge_v1/retrain_heads/queue.log; say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') $*" >> $O/mixed_queue.log; }
work() { until grep -qE "$2" $Q; do sleep 30; done; say "GPU$1 START"; for t in 1 2 3 4 5; do nice -n 10 python3 mixed.py run cuda:$1 >> $O/mixed_gpu$1.log 2>&1 && { say "GPU$1 DONE"; return; }; say "GPU$1 RETRY"; sleep 60; done; say "GPU$1 HALT"; }
say QUEUED; work 3 "CACHE_COMPLETE|CACHE_HALT|FIT_HALT" & work 1 "FIT_SCORED|FIT_HALT" & wait
[ "$(ls $O/mixed_parts/*.parquet 2>/dev/null | wc -l)" = 47 ] || { say MIXED_HALT parts; exit 1; }
nice -n 5 python3 score_mixed.py 2000 >> $O/mixed_score.log 2>&1 && say MIXED_SCORED || say MIXED_HALT scoring
