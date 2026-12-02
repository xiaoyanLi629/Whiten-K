#!/bin/bash
# perturb_launch.sh JOBS [SLOTS_PER_GPU]   (2026-11-30; derived from things_launch.sh)
# Runs the Perturb-seq jobs (q8) on this machine, one process per (source, cell line, outer fold); the queue file lists one job per line:
#     source line fold
# Arms, seeds, evaluation epochs and the per-source learning rates come from the environment (ARMS, SEEDS, EVAL_EPOCHS, LR_ESM2, LR_GENEPT).
# Several launchers may serve the same queue: a job is claimed by an atomic mkdir on the shared disk; the training script skips arms whose output exists.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
PREP=${PREP:-$P/external_data/perturb4/prep}      # PREP overrides the prep directory (the random-split variant has its own)
O=${OUT:-$P/outputs/perturb/q8}          # OUT overrides the output directory (a second learning-rate setting needs its own directory)
Q=$1; K=${2:-4}
mkdir -p $O/logs $O/claims
NG=$(nvidia-smi -L | wc -l)
GPUS=${GPUS:-$(seq 0 $((NG - 1)))}
ARMS=${ARMS:-mse,pw8,pw16,pw32,pw64,pw128,snr8,snr16,snr32,snr64,snrw96,snr16p64,snr32p64}
SEEDS=${SEEDS:-0,1,2}
LR_ESM2=${LR_ESM2:?set LR_ESM2 (from the pilot)}
LR_GENEPT=${LR_GENEPT:?set LR_GENEPT (from the pilot)}
EVAL_EPOCHS=${EVAL_EPOCHS:-2,4,6,8,10,15,20,30,40,60,80,100}
echo "$(date '+%m-%d %T') start perturb queue $Q: cards [$(echo $GPUS | tr '\n' ' ')] x $K slots, lr esm2 $LR_ESM2 genept $LR_GENEPT, arms $ARMS" >> $O/progress.log
slot() {
  local g=$1
  while read -r source line fold; do
    [ -z "$source" ] && continue
    case "$source" in \#*) continue;; esac
    tag=${source}_${line}_f${fold}
    case "$source" in esm2) LR=$LR_ESM2;; genept) LR=$LR_GENEPT;; *) echo "bad source $source"; continue;; esac
    mkdir $O/claims/$tag 2>/dev/null || continue
    echo "$(hostname) g$g $(date '+%m-%d %T')" > $O/claims/$tag/host
    ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train.py --prep $PREP --source $source --line $line --fold $fold \
        --out $O --arms $ARMS --seeds $SEEDS --lr $LR --eval-epochs $EVAL_EPOCHS ) < /dev/null >> $O/logs/$tag.log 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then rm -f $O/claims/$tag/host; rmdir $O/claims/$tag; fi     # a failed job must not stay claimed
    echo "$(date '+%m-%d %T') g$g $tag rc=$rc $(tail -1 $O/logs/$tag.log | cut -c1-80)" >> $O/progress.log
  done < $C/queues/$Q.txt
}
pids=""
for g in $GPUS; do for s in $(seq 1 $K); do slot $g & pids="$pids $!"; sleep 2; done; done
wait $pids
echo "$(date '+%m-%d %T') perturb queue $Q finished" >> $O/progress.log
