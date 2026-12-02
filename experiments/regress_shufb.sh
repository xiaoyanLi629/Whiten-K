#!/bin/bash
# regress_shufb.sh: (1) --rank-shuffle 128 --shuffle-block 1 must reproduce the main-run outputs (identity map); (2) --shuffle-block 0 must reproduce the stored q14 outputs (full permutation).
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=$P/outputs/shufb_regress
rm -rf $O; mkdir -p $O/p1 $O/t1 $O/p0 $O/t0
run_p() { ( cd $C && env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_shufb.py --prep $P/external_data/perturb4/prep --source esm2 --line k562 --fold 0 --out $O/$1 --arms mse,pw32 --seeds 0,1 --lr 1e-3 --train-frac 1.0 --rank-shuffle 128 --shuffle-block $2 > $O/$1.log 2>&1 ); }
run_t() { ( cd $C && env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I things_train_shufb.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/clipL.npz --source clipL --subject 01 --fold 0 --out $O/$1 --arms mse,pw32 --seeds 0,1 --lr 1e-4 --train-frac 1.0 --rank-shuffle 128 --shuffle-block $2 --device cuda > $O/$1.log 2>&1 ); }
run_p p1 1 & run_t t1 1 & run_p p0 0 & run_t t0 0 &
wait
$PY -I - <<PYEOF
import numpy as np
P = "$P"; O = "$O"
f = lambda a: a.astype(np.float64)
for tag, a, b in (("perturb mse  block 1 vs main", "%s/p1/perturb/esm2_k562_f0_mse.npz" % O, "%s/outputs/perturb/q8/esm2_k562_f0_mse.npz" % P),
                  ("perturb pw32 block 1 vs main", "%s/p1/perturb/esm2_k562_f0_pw32.npz" % O, "%s/outputs/perturb/q8/esm2_k562_f0_pw32.npz" % P),
                  ("things  mse  block 1 vs main", "%s/t1/things/clipL_sub-01_f0_mse.npz" % O, "%s/outputs/things/q7/clipL_sub-01_f0_mse.npz" % P),
                  ("perturb mse  block 0 vs q14 ", "%s/p0/perturb/esm2_k562_f0_mse.npz" % O, "%s/outputs/perturb/q14_main/perturb/esm2_k562_f0_mse.npz" % P),
                  ("perturb pw32 block 0 vs q14 ", "%s/p0/perturb/esm2_k562_f0_pw32.npz" % O, "%s/outputs/perturb/q14_main/perturb/esm2_k562_f0_pw32.npz" % P),
                  ("things  pw32 block 0 vs q14 ", "%s/t0/things/clipL_sub-01_f0_pw32.npz" % O, "%s/outputs/perturb/q14_main/things/clipL_sub-01_f0_pw32.npz" % P)):
    try:
        x, y = np.load(a), np.load(b)
        d = float(np.abs(f(x["pred_seed"]) - f(y["pred_seed"][:2])).max())
        print("%-30s max |pred_seed diff| = %.3g ; r_seed %s vs %s" % (tag, d, np.round(x["r_seed"], 5).tolist(), np.round(y["r_seed"][:2], 5).tolist()))
    except Exception as e:
        print(tag, "ERROR", e)
PYEOF
echo REGRESS_SHUFB_DONE
