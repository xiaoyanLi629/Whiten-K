#!/bin/bash
# q12_run_all.sh: waits for the q10 chain, then runs the extended-epoch Perturb-seq runs: (i) main learning rates, (ii) lr 1e-4 for both sources (each queue served twice: the second pass retries failures).
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
step() { echo "$(date '+%m-%d %T') $*" >> $O/q12_chain.log; }
step "q12 chain waiting for the q10 chain"
until [ -f $O/Q10_RUN_DONE ]; do sleep 30; done
step "q10 chain done; q12 starts"
export EVAL_EPOCHS=2,4,6,8,10,15,20,30,40,60,80,100,150,200,300,400
LR_ESM2=1e-3 LR_GENEPT=3e-4 OUT=$O/q12_main bash $C/q12_launch.sh q12 3
LR_ESM2=1e-3 LR_GENEPT=3e-4 OUT=$O/q12_main bash $C/q12_launch.sh q12 3
step "q12 main-lr setting finished"
LR_ESM2=1e-4 LR_GENEPT=1e-4 OUT=$O/q12_lo bash $C/q12_launch.sh q12 3
LR_ESM2=1e-4 LR_GENEPT=1e-4 OUT=$O/q12_lo bash $C/q12_launch.sh q12 3
step "q12 lr-1e-4 setting finished"
echo done > $O/Q12_RUN_DONE
step "q12 chain done"
