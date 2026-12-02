#!/bin/bash
# run_perdir_b_retry.sh: reruns the four (triple, fold) cells of run_perdir_b.sh that the kernel killed for lack of memory (12 processes at once), two at a time.
P=${PROJECT}
PY=python3
cd $P
G=$P/outputs/tournament/co/gpu3
one() {   # one TAG FOLD MSE PW SNR
  env PERDIR_TAG=$1 PERDIR_SKIP_EXPECTED=1 PERDIR_SPECS="{\"mse\":\"$3\",\"pw\":\"$4\",\"snr\":\"$5\"}" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TRIBE_THREADS=8 CUDA_VISIBLE_DEVICES= \
     $PY $G/run_with_fold8.py an_perdir_b.py $2 > $P/outputs/omni/arch/perdir_$1_f$2.log 2>&1
}
( one b9 5 ea_mse6 ea_pw9 ea_snr9 ) &
( one b15 2 ea_mse9 ea_pw15 ea_snr15 ) &
wait
( one b15 5 ea_mse9 ea_pw15 ea_snr15 ) &
( one b18 5 ea_mse ea_pw18 ea_snr18 ) &
wait
echo "PERDIR_B_RETRY_DONE $(date '+%m-%d %T')" > $P/outputs/omni/arch/PERDIR_B_RETRY_DONE
