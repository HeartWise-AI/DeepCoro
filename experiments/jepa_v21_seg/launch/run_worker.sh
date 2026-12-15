#!/bin/bash
# Restart a v21 training worker with the launcher's exact environment (launch_integrated_resumable.py lines 179-181).
# Usage: run_worker.sh RUN_DIR   (resume auto; appends to RUN_DIR/training.log)
R=${1:?RUN_DIR}; S=$R/source
export PYTHONPATH=$S:$S/echojepa PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $S && /usr/bin/python $S/train_integrated_resumable.py --config $R/run_config.json --resume auto >> $R/training.log 2>&1
echo "EXIT $?" >> $R/training.log
