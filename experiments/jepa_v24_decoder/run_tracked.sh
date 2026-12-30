#!/bin/bash
# run_tracked.sh ARM DEVICE: launch_arm.sh, then stay alive as long as the detached trainer, so that `track start` sees the whole run.
cd /volume/DeepCoro/experiments/step3; bash v24v25_prep/launch_arm.sh "$1" "$2" || exit 1
case $1 in v24) R=integrated_v24_run1;; ctl) R=integrated_v24v25_ctl_run1;; esac
P=$(python3 -c "import json;print(json.load(open('$R/process.json'))['pid'])"); echo "trainer PID $P"; while kill -0 $P 2>/dev/null; do sleep 30; done; echo "TRAINER_ENDED $(TZ=America/Toronto date '+%F %H:%M ET')"
