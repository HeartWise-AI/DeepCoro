#!/bin/bash
# Wait for my own job on this GPU to end, then cache. Usage: run_cache.sh GPU QUEUE_LOG PATTERN   (never GPU 0)
cd "$(dirname "$0")"; export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore; g=$1; [ "$g" = 1 ] || [ "$g" = 3 ] || exit 1; O=/volume/DeepCoro/experiments/step3/merge_v1/retrain_heads
say() { echo "$(TZ=America/Toronto date '+%m-%d %H:%M ET') GPU$g $*" >> $O/queue.log; }
say QUEUED; until grep -qE "$3" "$2"; do sleep 20; done; sleep 15
for t in 1 2 3 4 5 6; do say START; nice -n 10 python3 cache.py run cuda:$g >> $O/cache_gpu$g.log 2>&1 && { say WORKER_DONE; exit 0; }; say RETRY; sleep 60; done; say CACHE_HALT
