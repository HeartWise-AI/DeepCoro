#!/bin/bash
cd /volume/DeepCoro/experiments/lesions_v1/v21_lesion_eval_v1; export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
for a in NEW CTL; do python extract_v21.py $a /volume/DeepCoro/experiments/step3/curated_test_bags_v1_canonv2/bags.json test_$a cuda:0 >> log_test_$a.txt 2>&1; echo "EXTRACT_EXIT $a $? $(TZ=America/Toronto date '+%F %H:%M ET')" >> log_test.txt; done
