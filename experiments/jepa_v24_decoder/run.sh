cd /volume/DeepCoro/experiments/step3/v24_prep/teacher_swap; export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4; D=$1
python build.py $D > build.log 2>&1; echo "EXIT $?" >> build.log; grep -q BUILD_DONE build.log || exit 1
for t in T4 T5; do BRANCH_W=3 python ../decoder_screen/train_w.py --manifest $PWD/$t/manifest.json --out $PWD/$t/run --device $D --lr 1e-4 --epochs 30 --workers 4 --memory-gb 8 > $t.log 2>&1; echo "EXIT $?" >> $t.log; done
