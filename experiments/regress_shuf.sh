#!/bin/bash
# regress_shuf.sh: (1) with --rank-shuffle 0 the rank-shuffle scripts must reproduce the stored main-run outputs; (2) a smoke run with --rank-shuffle 128: finite outputs, y_te stored, r_seed reproduced from y_te.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=$P/outputs/shuf_regress
rm -rf $O; mkdir -p $O/p0 $O/t0 $O/p128 $O/t128
( cd $C && env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_shuf.py --prep $P/external_data/perturb4/prep --source esm2 --line k562 --fold 0 \
   --out $O/p0 --arms mse,pw32 --seeds 0,1 --lr 1e-3 --train-frac 1.0 --rank-shuffle 0 > $O/p0.log 2>&1 ) &
( cd $C && env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I things_train_shuf.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/clipL.npz \
   --source clipL --subject 01 --fold 0 --out $O/t0 --arms mse,pw32 --seeds 0,1 --lr 1e-4 --train-frac 1.0 --rank-shuffle 0 --device cuda > $O/t0.log 2>&1 ) &
( cd $C && env CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_shuf.py --prep $P/external_data/perturb4/prep --source esm2 --line k562 --fold 0 \
   --out $O/p128 --arms mse,pw32,pw128 --seeds 0,1 --lr 1e-3 --train-frac 1.0 --rank-shuffle 128 > $O/p128.log 2>&1 ) &
( cd $C && env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I things_train_shuf.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/clipL.npz \
   --source clipL --subject 01 --fold 0 --out $O/t128 --arms mse,pw32,pw128,pw256 --seeds 0,1 --lr 1e-4 --train-frac 1.0 --rank-shuffle 128 --device cuda > $O/t128.log 2>&1 ) &
wait
$PY -I - <<PYEOF
import numpy as np, glob
P = "$P"; O = "$O"
f = lambda a: a.astype(np.float64)
for tag, a, b in (("perturb mse  (shuffle 0)", "%s/p0/esm2_k562_f0_mse.npz" % O, "%s/outputs/perturb/q8/esm2_k562_f0_mse.npz" % P),
                  ("perturb pw32 (shuffle 0)", "%s/p0/esm2_k562_f0_pw32.npz" % O, "%s/outputs/perturb/q8/esm2_k562_f0_pw32.npz" % P),
                  ("things mse   (shuffle 0)", "%s/t0/clipL_sub-01_f0_mse.npz" % O, "%s/outputs/things/q7/clipL_sub-01_f0_mse.npz" % P),
                  ("things pw32  (shuffle 0)", "%s/t0/clipL_sub-01_f0_pw32.npz" % O, "%s/outputs/things/q7/clipL_sub-01_f0_pw32.npz" % P)):
    x, y = np.load(a), np.load(b)
    d = float(np.abs(f(x["pred_seed"]) - f(y["pred_seed"][:2])).max())
    print("%-26s max |pred_seed diff| = %.3g ; r_seed %s vs %s" % (tag, d, np.round(x["r_seed"], 5).tolist(), np.round(y["r_seed"][:2], 5).tolist()))
def colr(p, y):
    p = p - p.mean(0); y = y - y.mean(0)
    return float(np.mean((p * y).sum(0) / np.sqrt((p * p).sum(0) * (y * y).sum(0) + 1e-24)))
for ds, d, names in (("perturb", "p128", ["mse", "pw32", "pw128"]), ("things", "t128", ["mse", "pw32", "pw128", "pw256"])):
    ys = []
    for arm in names:
        p = glob.glob("%s/%s/*_f0_%s.npz" % (O, d, arm))[0]
        z = np.load(p)
        ps = f(z["pred_seed"]); yt = f(z["y_te"])
        assert np.isfinite(ps).all() and np.isfinite(yt).all()
        rr = [colr(ps[s], yt) for s in range(ps.shape[0])]
        print("%-8s shuffle128 %-6s y_te %s  r_seed stored %s  recomputed from y_te %s  diff %.1e" % (ds, arm, yt.shape, np.round(z["r_seed"], 4).tolist(), np.round(rr, 4).tolist(), max(abs(np.array(rr) - z["r_seed"]))))
        ys.append(yt)
    print("%-8s y_te identical across arms: %s" % (ds, all(np.array_equal(ys[0], y) for y in ys[1:])))
PYEOF
echo REGRESS_SHUF_DONE
