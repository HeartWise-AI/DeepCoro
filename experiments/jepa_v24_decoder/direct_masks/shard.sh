#!/bin/bash
# shard.sh I OF : run one part of the validation set, retrying after a crash (the script resumes from its last save)
cd "$(dirname "$0")"; export PYTHONFAULTHANDLER=1 PYTHONWARNINGS=ignore
for t in 1 2 3 4 5; do python run_n.py cuda:0 0 $1 $2 >> shard$1.log 2>&1; r=$?; echo "EXIT $r try $t" >> shard$1.log; [ $r = 0 ] && exit 0; sleep 10; done
