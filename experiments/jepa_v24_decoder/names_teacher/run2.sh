#!/bin/bash
# builds the masks if needed, then trains U5 and U6 one at a time on GPU 0, each only once 9 GB are free there
cd "$(dirname "$0")"; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 PYTHONFAULTHANDLER=1; D=cuda:0
for t in 1 2 3; do grep -q BUILD_DONE build.log 2>/dev/null && break; python build.py $D > build.log 2>&1; echo "EXIT $?" >> build.log; done; grep -q BUILD_DONE build.log || exit 1
for a in U5 U6; do for k in 1 2 3 4 5 6; do
  until [ "$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 9000 ]; do sleep 30; done
  BRANCH_W=3 python ../decoder_screen/train_w.py --manifest $PWD/$a/manifest.json --out $PWD/$a/run --device $D --lr 1e-4 --epochs 30 --workers 4 --memory-gb 8 > $a.log 2>&1; r=$?; echo "EXIT $r" >> $a.log; [ $r = 0 ] && break; sleep 60
done; [ $r = 0 ] || exit 1; done; echo TRAIN_DONE > done.txt
