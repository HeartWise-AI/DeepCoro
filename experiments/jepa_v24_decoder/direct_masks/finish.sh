#!/bin/bash
# part 0 starts when part 1 or 2 ends; retries any unfinished part; then scores
cd "$(dirname "$0")"
while pgrep -f "run_n.py cuda:0 0 1 3" >/dev/null && pgrep -f "run_n.py cuda:0 0 2 3" >/dev/null; do sleep 20; done
./shard.sh 0 3
while pgrep -f "run_n.py cuda:0 0 [12] 3" >/dev/null; do sleep 20; done
for i in 1 2; do grep -q N_DONE shard$i.log || ./shard.sh $i 3; done
PYTHONWARNINGS=ignore python score_n.py > score.log 2>&1; echo "SCORE EXIT $?" >> score.log
