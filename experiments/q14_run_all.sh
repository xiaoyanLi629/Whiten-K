#!/bin/bash
# q14_run_all.sh: the rank-shuffle experiment (pre-specification log): THINGS and Perturb-seq at the main learning rates, each queue served twice (the second pass retries failures).
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
H=$(hostname | sed 's/host-//' | cut -c1-8)
S=${SLOTS:-6}
step() { echo "$(date '+%m-%d %T') $H $*" >> $O/q14_chain.log; }
step "q14 chain starts"
for i in 1 2; do OUT=$O/q14_main LR_ESM2=1e-3 LR_GENEPT=3e-4 LR_CLIPL=1e-4 LR_DINOV2L=1e-5 bash $C/q14_launch.sh q14 $S; done
step "q14 chain done on $H"
