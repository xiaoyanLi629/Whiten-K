#!/bin/bash
# pro_chain_e.sh (2026-11-30): the small experiments that were pre-registered in the pre-specification log (13:00 q13, 13:20 q14, 12:15 q10b) on the extra two-card rented instance:
# q13 (whitened-output arms; main, alternative and low learning rates), q14 (rank-shuffled targets), q10b (finer K grid of the training-size experiment).  SLOTS = jobs per card.
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
H=$(hostname | sed 's/host-//' | cut -c1-8)
step() { echo "$(date '+%m-%d %T') $H $*" >> $O/pro_e_chain.log; }
step "chain starts (slots per card ${SLOTS:-6}, cards $(nvidia-smi -L | wc -l), cpus $(nproc))"
SLOTS=${SLOTS:-6} bash $C/q13_run_all.sh
step "q13 done"
SLOTS=${SLOTS:-6} bash $C/q14_run_all.sh
step "q14 done"
bash $C/q10b_run_all.sh
step "q10b done"
echo "done $(date '+%m-%d %T')" > $O/PRO_E_CHAIN_DONE
step "chain done"
