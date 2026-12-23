#!/bin/bash
# prereg_names210.md: export batch 3, then the comparison. Usage: run_names210.sh GPU (1 or 3). Only when batch 3 is at 100 of 100.
set -euo pipefail; G=$1; [ "$G" != 0 ] || { echo "GPU 0 is reserved"; exit 1; }
B=/volume/DeepCoro/experiments/nb3_arcade_pilot; umask 077; mkdir -p $B/branch_annot/v3/work/export
IDS=$B/branch_annot/v3/project_ids.json python -W ignore $B/blind_read/export.py $B/branch_annot/v3/work/export
n=$(ls $B/branch_annot/v3/work/export/*.npz | wc -l); [ "$n" = 100 ] || { echo "only $n of 100 exported: stop"; exit 1; }
cd $B/seg_train/v5; PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 python -u names210.py cuda:$G
echo "EXIT comparison"
# prereg_curve210.md: performance versus number of images, on GPU 1 and 3 where there is room
F=(); while [ ${#F[@]} -eq 0 ]; do for g in 3 1; do [ "$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 16000 ] && F+=($g) || true; done; [ ${#F[@]} -gt 0 ] || sleep 120; done
i=0; P=(); for g in "${F[@]}"; do PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 python -u curve210.py cuda:$g $i ${#F[@]} > curve210_$i.log 2>&1 & P+=($!); i=$((i+1)); done
for p in "${P[@]}"; do wait $p; done; OMP_NUM_THREADS=2 nice -n 10 python -W ignore curve210_score.py > curve210_score.log 2>&1; echo "CURVE_DONE"
