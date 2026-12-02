#!/bin/bash
# leak_run.sh: runs perturb_train.py on the perturbed prep directories (cell esm2 / k562 / fold 0; two seeds, three eval epochs) and compares.
P=${PROJECT}
PY=python3
L=$P/external_data/perturb4/leak
O=$P/outputs/perturb/leak
ARMS=mse,pw32,snr32,snrw96
rm -rf $L $O; mkdir -p $L $O
$PY -I $P/external_data/perturb_code/audit/make_perturbed.py $P/external_data/perturb4/prep $L k562 0 > $O/make.log 2>&1
cat $O/make.log
i=0
for tag in base base2 tgt_test oth_test oth_iv feat_test feat_iv tgt_iv; do
  prep=$L/$tag; [ $tag = base2 ] && prep=$L/base
  g=$((i % 2)); i=$((i + 1))
  ( cd $P/external_data/perturb_code && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train.py --prep $prep --source esm2 --line k562 --fold 0 \
      --out $O/$tag --arms $ARMS --seeds 0,1 --eval-epochs 2,10,30 --lr 1e-4 > $O/$tag.log 2>&1 ) &
done
wait
$PY -I $P/external_data/perturb_code/audit/leak_compare.py $O $ARMS esm2 k562 0 > $O/compare.txt 2>&1
echo LEAK_DONE >> $O/compare.txt
