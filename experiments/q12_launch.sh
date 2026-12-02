#!/bin/bash
# q12_launch.sh QUEUE [SLOTS_PER_GPU]   (2026-11-30): Perturb-seq with an extended epoch grid (q12; pre-specification log).  Queue lines: dataset source unit fold (dataset = perturb).
# Environment: OUT, LR_ESM2, LR_GENEPT, EVAL_EPOCHS, SEEDS, ARMS.  Same logic as q10_launch.sh (claims by atomic mkdir; failed jobs release their claim); perturb_train_nfrac.py with --train-frac 1.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=${OUT:?set OUT}
LR_ESM2=${LR_ESM2:?}; LR_GENEPT=${LR_GENEPT:?}
EVAL_EPOCHS=${EVAL_EPOCHS:?}
SEEDS=${SEEDS:-0,1,2}
ARMS=${ARMS:-mse,pw8,pw16,pw32,pw64,pw128}
Q=$1; K=${2:-3}
mkdir -p $O/logs $O/claims $O/perturb
NG=$(nvidia-smi -L | wc -l)
GPUS=${GPUS:-$(seq 0 $((NG - 1)))}
echo "$(date '+%m-%d %T') start q12 queue $Q: lr esm2 $LR_ESM2 genept $LR_GENEPT epochs $EVAL_EPOCHS cards [$(echo $GPUS | tr '\n' ' ')] x $K slots" >> $O/progress.log
slot() {
  local g=$1
  while read -r ds src unit fold; do
    [ -z "$ds" ] && continue
    case "$ds" in \#*) continue;; esac
    tag=${ds}_${src}_${unit}_f${fold}
    case "$src" in esm2) LR=$LR_ESM2;; genept) LR=$LR_GENEPT;; *) echo "bad source"; continue;; esac
    mkdir $O/claims/$tag 2>/dev/null || continue
    echo "$(hostname) g$g $(date '+%m-%d %T')" > $O/claims/$tag/host
    ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_nfrac.py --prep $P/external_data/perturb4/prep --source $src --line $unit --fold $fold \
        --out $O/perturb --arms $ARMS --seeds $SEEDS --lr $LR --eval-epochs $EVAL_EPOCHS --train-frac 1.0 ) < /dev/null >> $O/logs/$tag.log 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then rm -f $O/claims/$tag/host; rmdir $O/claims/$tag; fi
    echo "$(date '+%m-%d %T') g$g $tag rc=$rc $(tail -n 1 $O/logs/$tag.log | cut -c1-80)" >> $O/progress.log
  done < $C/queues/$Q.txt
}
pids=""
for g in $GPUS; do for s in $(seq 1 $K); do slot $g & pids="$pids $!"; sleep 2; done; done
wait $pids
echo "$(date '+%m-%d %T') q12 queue $Q finished" >> $O/progress.log
