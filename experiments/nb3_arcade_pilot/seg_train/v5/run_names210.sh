#!/bin/bash
# prereg_names210.md: export batch 3, then the comparison. Usage: run_names210.sh GPU (1 or 3). Only when batch 3 is at 100 of 100.
set -euo pipefail; G=$1; [ "$G" != 0 ] || { echo "GPU 0 is reserved"; exit 1; }
B=/volume/DeepCoro/experiments/nb3_arcade_pilot; umask 077; mkdir -p $B/branch_annot/v3/work/export
IDS=$B/branch_annot/v3/project_ids.json python -W ignore $B/blind_read/export.py $B/branch_annot/v3/work/export
n=$(ls $B/branch_annot/v3/work/export/*.npz | wc -l); [ "$n" = 100 ] || { echo "only $n of 100 exported: stop"; exit 1; }
cd $B/seg_train/v5; PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 python -u names210.py cuda:$G
