#!/bin/bash
# pilot_run.sh (2026-11-30): learning-rate pilot of the Perturb-seq experiment, as pre-registered (pre-specification log):
# K562, outer fold 4 (its inner-validation fold is fold 0), plain-MSE arm only, seeds 0,1,2, inner phase only (nothing is written, the outer test
# fold is never scored), learning rates 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, each source separately.
P=${PROJECT}
PY=python3
O=$P/outputs/perturb/pilot
mkdir -p $O
i=0
for src in esm2 genept; do
  for lr in 1e-3 3e-4 1e-4 3e-5 1e-5; do
    g=$((i % 2)); i=$((i + 1))
    ( cd $P/external_data/perturb_code && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train.py --prep $P/external_data/perturb4/prep \
        --source $src --line k562 --fold 4 --out $O/scratch --arms mse --seeds 0,1,2 --lr $lr --inner-only ) > $O/${src}_lr${lr}.log 2>&1 &
  done
done
wait
echo "$(date '+%m-%d %T') pilot finished" > $O/DONE
