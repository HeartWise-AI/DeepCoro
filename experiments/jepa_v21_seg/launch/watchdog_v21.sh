#!/bin/bash
# v21 watchdog (tmux v21watch). Every 5 min:
#  - for NEW and CTL: if the worker is dead and the run is not finished (no epoch_02_val/val_predictions.parquet),
#    archive failure.json with a timestamp and restart from the last resume state with run_worker.sh (launcher env),
#    at most 3 restarts per run; after that, write STOPPED_NEEDS_HUMAN and leave it.
#  - DESC (no-2025 descriptive arm): when no DESC run exists and a GPU has >= 22 GB free, launch it with launch_v21.sh.
# Log: v21_prep/watchdog.log (times in ET).
S=/volume/DeepCoro/experiments/step3; V=$S/v21_prep; LOG=$V/watchdog.log
say(){ echo "$(TZ=America/Toronto date '+%Y-%m-%d %H:%M') ET $*" >> $LOG; }
oomk(){ awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events; }
OOM=$(oomk); say "watchdog started (container OOM-kill counter $OOM)"
while true; do
  o=$(oomk); [ "$o" != "$OOM" ] && { say "container OOM-kill counter rose $OOM -> $o (kernel killed a process in this container)"; OOM=$o; }
  for A in NEW CTL DESC; do
    R=$S/integrated_v21_${A}_run1
    [ -d $R ] || continue
    [ -f $R/epoch_02_val/val_predictions.parquet ] && continue
    [ -f $R/STOPPED_NEEDS_HUMAN ] && continue
    pgrep -f "integrated_v21_${A}_run1/source/train_integrated_resumable" >/dev/null && continue
    n=$(cat $R/watchdog_restarts 2>/dev/null || echo 0)
    if [ $n -ge 3 ]; then touch $R/STOPPED_NEEDS_HUMAN; say "$A dead after 3 restarts: STOPPED_NEEDS_HUMAN"; continue; fi
    [ -f $R/failure.json ] && mv $R/failure.json $R/failure_$(date +%Y%m%d_%H%M%S).json
    echo $((n+1)) > $R/watchdog_restarts
    echo "=== watchdog restart $((n+1)) $(date -u) ===" >> $R/training.log
    tmux kill-session -t v21run_${A} 2>/dev/null
    tmux new-session -d -s v21run_${A} "$V/run_worker.sh $R; sleep infinity"
    say "$A worker was dead: restart $((n+1)) from resume state (tmux v21run_${A}); container OOM-kill counter $(oomk)"
  done
  if [ ! -d $S/integrated_v21_DESC_run1 ]; then
    for g in 0 1 2 3; do
      free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
      if [ "$free" -ge 22000 ]; then
        say "GPU $g has $free MiB free: launching DESC"
        tmux new-session -d -s v21desc "cd $V && bash launch_v21.sh DESC cuda:$g >> $V/launch_desc.log 2>&1; sleep infinity"
        sleep 600; break
      fi
    done
  fi
  sleep 300
done
