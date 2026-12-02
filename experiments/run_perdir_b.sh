#!/bin/bash
# run_perdir_b.sh: the per-direction analysis (an_perdir) of the Algonauts stored predictions at other training budgets (step 0 of follow-up 2 of the theory synthesis; no training).
# Triples (MSE epochs, PCA-white epochs, SNR epochs): b9 = (6, 9, 9), b15 = (9, 15, 15), b18 = (12, 18, 18); the 12-epoch triple is the existing perdir_all.json.  CPU only.
P=${PROJECT}
PY=python3
cd $P
G=$P/outputs/tournament/co/gpu3
run() {   # run TAG MSE PW SNR
  tag=$1
  for f in 5 7 2 8; do
    ( env PERDIR_TAG=$tag PERDIR_SKIP_EXPECTED=1 PERDIR_SPECS="{\"mse\":\"$2\",\"pw\":\"$3\",\"snr\":\"$4\"}" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TRIBE_THREADS=8 CUDA_VISIBLE_DEVICES= \
        $PY $G/run_with_fold8.py an_perdir_b.py $f > $P/outputs/omni/arch/perdir_${tag}_f$f.log 2>&1 ) &
  done
}
run b9 ea_mse6 ea_pw9 ea_snr9
run b15 ea_mse9 ea_pw15 ea_snr15
run b18 ea_mse ea_pw18 ea_snr18
wait
echo "PERDIR_B_ALL_DONE $(date '+%m-%d %T')" > $P/outputs/omni/arch/PERDIR_B_DONE
