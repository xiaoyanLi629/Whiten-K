#!/bin/bash
# q8_run_all.sh (2026-11-30): the whole q8 chain on this machine, in the order of the pre-registration.
#   1. main run (13 arms x 3 seeds x 40 cells; lr esm2 1e-3, genept 3e-4 from the pilot) -> outputs/perturb/q8
#   2. main analysis (variants all, esm2, genept, no_f0; 10000 bootstrap replicates)       -> outputs/perturb/q8_result_*.json
#   3. secondary split: random perturbation folds (9 arms x 3 seeds x 40 cells, main lr)   -> outputs/perturb/q8_rand (+ analysis, variant all)
#   4. learning-rate sensitivity, rule "largest lr whose median best epoch is interior": genept 1e-3 (esm2 identical to the main run, its
#      outputs are linked)                                                                  -> q8_alt (+ analysis)
#   5. learning-rate sensitivity in the other direction (added after the audit read the rule differently): both sources 1e-4 -> q8_alt_lo (+ analysis)
# Secondary analyses use the delta0 of the main run (--delta0-from).  Nothing here looks at a result; every decision rule is in the analysis script.
# Writes outputs/perturb/Q8_CHAIN_DONE at the end.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=$P/outputs/perturb
PREP=$P/external_data/perturb4/prep
ARMS13=mse,pw8,pw16,pw32,pw64,pw128,snr8,snr16,snr32,snr64,snrw96,snr16p64,snr32p64
ARMS9=mse,pw8,pw16,pw32,pw64,snr8,snr16,snr32,snr64
launch() {       # launch RUNNAME: the queue is served twice, the second pass retries jobs that failed (an OOM next to the other session's jobs, say)
  bash $C/perturb_launch.sh q8 3
  bash $C/perturb_launch.sh q8 3
}
step() { echo "$(date '+%m-%d %T') $*" >> $O/chain.log; }
analyse() {      # analyse PREP OUTDIR PREFIX LOGFILE EXTRA...
  local prep=$1 outd=$2 prefix=$3 logf=$4; shift 4
  ( cd $C && CUDA_VISIBLE_DEVICES=0 $PY -I perturb_analyze.py $prep $outd $prefix --reps 10000 "$@" ) > $logf 2>&1
}
step "chain start"
export LR_ESM2=1e-3 LR_GENEPT=3e-4
ARMS=$ARMS13 OUT=$O/q8 PREP=$PREP launch
step "main run finished"
analyse $PREP $O/q8 $O/q8_result $O/q8_analysis.log --variants all,esm2,genept,no_f0 --expect-arms $ARMS13 --expect-lr esm2=0.001,genept=0.0003
step "main analysis finished"
# secondary split (random perturbation folds)
ARMS=$ARMS9 OUT=$O/q8_rand PREP=$P/external_data/perturb4/prep_rand launch
step "random-split run finished"
analyse $P/external_data/perturb4/prep_rand $O/q8_rand $O/q8_rand_result $O/q8_rand_analysis.log --variants all --expect-arms $ARMS9 --expect-lr esm2=0.001,genept=0.0003 --delta0-from $O/q8_result_all.json
step "random-split analysis finished"
# alternative learning rate (rule: largest lr with an interior median; only genept differs from the main run)
mkdir -p $O/q8_alt
for f in $O/q8/esm2_*.npz; do ln -sf $f $O/q8_alt/$(basename $f); done
export LR_ESM2=1e-3 LR_GENEPT=1e-3
ARMS=$ARMS13 OUT=$O/q8_alt PREP=$PREP launch
step "alt run finished"
analyse $PREP $O/q8_alt $O/q8_alt_result $O/q8_alt_analysis.log --variants all,genept --expect-arms $ARMS13 --expect-lr esm2=0.001,genept=0.001 --delta0-from $O/q8_result_all.json
step "alt analysis finished"
# lower learning rate for both sources
export LR_ESM2=1e-4 LR_GENEPT=1e-4
ARMS=$ARMS13 OUT=$O/q8_alt_lo PREP=$PREP launch
step "alt_lo run finished"
analyse $PREP $O/q8_alt_lo $O/q8_alt_lo_result $O/q8_alt_lo_analysis.log --variants all --expect-arms $ARMS13 --expect-lr esm2=0.0001,genept=0.0001 --delta0-from $O/q8_result_all.json
step "alt_lo analysis finished"
echo done > $O/Q8_CHAIN_DONE
step "chain done"
