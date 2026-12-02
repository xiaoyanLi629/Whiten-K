#!/bin/bash
# q10_run_all.sh: waits for the q8 chain, then runs the training-set-size experiment for f = 0.5 and f = 0.25 (each queue served twice: the second pass retries failed jobs).
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
step() { echo "$(date '+%m-%d %T') $*" >> $O/q10_chain.log; }
step "q10 chain waiting for the q8 chain"
until [ -f $O/Q8_CHAIN_DONE ]; do sleep 30; done
step "q8 chain done; q10 starts"
for FRAC in 0.5 0.25; do
  TAG=$(python3 -c "print('f%d' % round(100 * $FRAC))")
  EP=$(python3 -c "print(','.join(str(round(e / $FRAC)) for e in [2,4,6,8,10,15,20,30,40,60,80,100]))")
  export FRAC EVAL_EPOCHS=$EP OUT=$O/q10_$TAG
  bash $C/q10_launch.sh q10 3
  bash $C/q10_launch.sh q10 3
  step "q10 $TAG finished (frac $FRAC, epochs $EP)"
done
echo done > $O/Q10_RUN_DONE
step "q10 chain done"
