#!/bin/bash
# q15_run_all.sh: block-wise rank-shuffle dose-response (README q15): block sizes 4, 16, 64 (1 = original task = main runs, 128 = the full permutation of q14), THINGS and Perturb-seq at the main learning rates.
# Waits for the chain that is already running on this instance (PRO_E_CHAIN_DONE), then serves each block size's queue twice.
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
H=$(hostname | sed 's/host-//' | cut -c1-8)
S=${SLOTS:-8}
step() { echo "$(date '+%m-%d %T') $H $*" >> $O/q15_chain.log; }
step "q15 chain waiting for PRO_E_CHAIN_DONE"
until [ -f $O/PRO_E_CHAIN_DONE ]; do sleep 20; done
step "q15 starts"
for B in 4 16 64; do
  for i in 1 2; do OUT=$O/q15_b$B BLOCK=$B LR_ESM2=1e-3 LR_GENEPT=3e-4 LR_CLIPL=1e-4 LR_DINOV2L=1e-5 bash $C/q15_launch.sh q14 $S; done
  step "q15 block $B finished"
done
echo done > $O/Q15_RUN_DONE
step "q15 chain done"
