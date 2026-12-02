#!/bin/bash
# q10b_run_all.sh (2026-11-30; pre-specification log): the finer K grid of the training-size experiment, to be started on a rented instance once its q11 jobs are done.
# THINGS pw24, pw48, pw96 and Perturb-seq pw12, pw24, pw48 at f = 1, 0.5, 0.25 (outputs q10b_f100 / q10b_f50 / q10b_f25).  Each queue is served twice (the second pass retries failed jobs).
P=${PROJECT}
C=$P/external_data/perturb_code
O=$P/outputs/perturb
H=$(hostname | sed 's/host-//' | cut -c1-8)
step() { echo "$(date '+%m-%d %T') $H $*" >> $O/q10b_chain.log; }
step "q10b chain starts"
for FRAC in 1.0 0.5 0.25; do
  TAG=$(python3 -c "print('f%d' % round(100 * $FRAC))")
  EP=$(python3 -c "print(','.join(str(round(e / $FRAC)) for e in [2,4,6,8,10,15,20,30,40,60,80,100]))")
  export FRAC EVAL_EPOCHS=$EP OUT=$O/q10b_$TAG ARMS_P=pw12,pw24,pw48 ARMS_T=pw24,pw48,pw96
  bash $C/q10_launch.sh q10 6
  bash $C/q10_launch.sh q10 6
  step "q10b $TAG finished (frac $FRAC, epochs $EP)"
done
step "q10b chain done on $H"
