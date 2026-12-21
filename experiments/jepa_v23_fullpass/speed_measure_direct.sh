#!/bin/bash
# amendment B1 speed test: time studies 100 -> 400 of a smoke run, record peak GPU memory, then stop the smoke run by PID.
B=$1; DIR=/volume/DeepCoro/experiments/step3/integrated_v23_smoke_bs$B; L=$DIR/direct_stderr.log; OUT=/volume/DeepCoro/experiments/step3/v23_prep/speed_bs$B.txt
pos() { tail -c 3000 $L 2>/dev/null | tr '\r' '\n' | grep -o '"train/study_position": [0-9]*' | tail -1 | grep -o '[0-9]*$'; }
until [ "$(pos)" -ge 500 ] 2>/dev/null; do sleep 10; done; t0=$(date +%s); p0=$(pos); peak=0
until [ "$(pos)" -ge 800 ] 2>/dev/null; do m=$(nvidia-smi -i 2 --query-gpu=memory.used --format=csv,noheader,nounits); [ $m -gt $peak ] && peak=$m; sleep 10; done
t1=$(date +%s); p1=$(pos)
echo "bs=$B studies $p0->$p1 in $((t1-t0)) s: $(python3 -c "print(round(($t1-$t0)/($p1-$p0),3))") s/study; peak GPU2 $peak MiB; $(TZ=America/Toronto date '+%H:%M ET')" | tee $OUT
PID=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)" | cut -d, -f2 | tr -d " " | head -1); [ -n "$PID" ] && kill -TERM $PID; echo "stopped $PID" >> $OUT
