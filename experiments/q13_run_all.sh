#!/bin/bash
# q13_run_all.sh: the whitened-output arms in the settings pre-registered in pre-specification log.  THINGS: main learning rates (CLIP 1e-4, DINOv2 1e-5) and the other rule's (1e-3, 3e-5);
# Perturb-seq: main (ESM2 1e-3, GenePT 3e-4), GenePT 1e-3 (alt), both 1e-4 (lo).  Each queue is served twice (the second pass retries failures).  Meant to run on a rented instance after q11 (SLOTS per card from the env, default 6).
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
H=$(hostname | sed 's/host-//' | cut -c1-8)
S=${SLOTS:-6}
step() { echo "$(date '+%m-%d %T') $H $*" >> $O/q13_chain.log; }
step "q13 chain starts"
run() {   # run NAME LR_ESM2 LR_GENEPT LR_CLIPL LR_DINOV2L QUEUE
  OUT=$O/q13_$1 LR_ESM2=$2 LR_GENEPT=$3 LR_CLIPL=$4 LR_DINOV2L=$5 bash $C/q13_launch.sh $6 $S
  OUT=$O/q13_$1 LR_ESM2=$2 LR_GENEPT=$3 LR_CLIPL=$4 LR_DINOV2L=$5 bash $C/q13_launch.sh $6 $S
  step "q13 $1 finished"
}
run main 1e-3 3e-4 1e-4 1e-5 q13a
run alt 1e-3 1e-3 1e-3 3e-5 q13b
run lo 1e-4 1e-4 1e-4 1e-5 q13c
step "q13 chain done on $H"
