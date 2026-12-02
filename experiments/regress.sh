#!/bin/bash
# regress.sh: with --train-frac 1 the nfrac scripts must reproduce the stored outputs of the main runs bit for bit (two seeds, two arms, one cell each)
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=$P/outputs/nfrac_regress
rm -rf $O; mkdir -p $O/perturb $O/things
( cd $C && env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_nfrac.py --prep $P/external_data/perturb4/prep --source esm2 --line k562 --fold 0 \
   --out $O/perturb --arms mse,pw32 --seeds 0,1 --lr 1e-3 --train-frac 1.0 > $O/perturb.log 2>&1 ) &
( cd $C && env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I things_train_nfrac.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/clipL.npz \
   --source clipL --subject 01 --fold 0 --out $O/things --arms mse,pw32 --seeds 0,1 --lr 1e-4 --train-frac 1.0 > $O/things.log 2>&1 ) &
wait
$PY -I - <<PYEOF
import numpy as np
P = "$P"; O = "$O"
for tag, a, b in (("perturb mse", "%s/perturb/esm2_k562_f0_mse.npz" % O, "%s/outputs/perturb/q8/esm2_k562_f0_mse.npz" % P),
                  ("perturb pw32", "%s/perturb/esm2_k562_f0_pw32.npz" % O, "%s/outputs/perturb/q8/esm2_k562_f0_pw32.npz" % P),
                  ("things mse", "%s/things/clipL_sub-01_f0_mse.npz" % O, "%s/outputs/things/q7/clipL_sub-01_f0_mse.npz" % P),
                  ("things pw32", "%s/things/clipL_sub-01_f0_pw32.npz" % O, "%s/outputs/things/q7/clipL_sub-01_f0_pw32.npz" % P)):
    x, y = np.load(a), np.load(b)
    d = float(np.abs(x["pred_seed"].astype(np.float64) - y["pred_seed"][:2].astype(np.float64)).max())
    print("%-14s max |pred_seed(nfrac, frac=1) - pred_seed(main)| = %.3g ; r_seed %s vs %s ; best_epoch %s vs %s" % (tag, d, np.round(x["r_seed"], 5).tolist(), np.round(y["r_seed"][:2], 5).tolist(), x["best_epoch"].tolist(), y["best_epoch"][:2].tolist()))
PYEOF
echo REGRESS_DONE
