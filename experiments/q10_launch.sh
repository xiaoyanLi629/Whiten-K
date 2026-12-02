#!/bin/bash
# q10_launch.sh QUEUE [SLOTS_PER_GPU]   (2026-11-30): training-set-size experiment (q10; pre-specification log).
# Queue lines: dataset source unit fold   (dataset = perturb | things; unit = cell line | subject).  Environment: OUT (output root), FRAC (training fraction),
# EVAL_EPOCHS (grid, already scaled by 1/FRAC), SEEDS.  Claims by atomic mkdir on the shared disk; the training scripts skip existing outputs.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=${OUT:?set OUT}
FRAC=${FRAC:?set FRAC}
EVAL_EPOCHS=${EVAL_EPOCHS:?set EVAL_EPOCHS}
SEEDS=${SEEDS:-0,1,2}
ARMS_P=${ARMS_P:-mse,pw8,pw16,pw32,pw64,pw128}
ARMS_T=${ARMS_T:-mse,pw8,pw16,pw32,pw64,pw128,pw256}
Q=$1; K=${2:-3}
mkdir -p $O/logs $O/claims $O/perturb $O/things
NG=$(nvidia-smi -L | wc -l)
GPUS=${GPUS:-$(seq 0 $((NG - 1)))}
echo "$(date '+%m-%d %T') start q10 queue $Q: frac $FRAC epochs $EVAL_EPOCHS cards [$(echo $GPUS | tr '\n' ' ')] x $K slots" >> $O/progress.log
slot() {
  local g=$1
  while read -r ds src unit fold; do
    [ -z "$ds" ] && continue
    case "$ds" in \#*) continue;; esac
    tag=${ds}_${src}_${unit}_f${fold}
    mkdir $O/claims/$tag 2>/dev/null || continue
    echo "$(hostname) g$g $(date '+%m-%d %T')" > $O/claims/$tag/host
    if [ "$ds" = perturb ]; then
      case "$src" in esm2) LR=1e-3;; genept) LR=3e-4;; *) echo "bad source"; continue;; esac
      ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_nfrac.py --prep $P/external_data/perturb4/prep --source $src --line $unit --fold $fold \
          --out $O/perturb --arms $ARMS_P --seeds $SEEDS --lr $LR --eval-epochs $EVAL_EPOCHS --train-frac $FRAC ) < /dev/null >> $O/logs/$tag.log 2>&1
    else
      case "$src" in clipL) LR=1e-4;; dinov2L) LR=1e-5;; *) echo "bad source"; continue;; esac
      ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I things_train_nfrac.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/${src}.npz \
          --source $src --subject $unit --fold $fold --out $O/things --arms $ARMS_T --seeds $SEEDS --lr $LR --eval-epochs $EVAL_EPOCHS --train-frac $FRAC --device cuda ) < /dev/null >> $O/logs/$tag.log 2>&1
    fi
    rc=$?
    if [ $rc -ne 0 ]; then rm -f $O/claims/$tag/host; rmdir $O/claims/$tag; fi
    echo "$(date '+%m-%d %T') g$g $tag rc=$rc $(tail -n 1 $O/logs/$tag.log | cut -c1-80)" >> $O/progress.log
  done < $C/queues/$Q.txt
}
pids=""
for g in $GPUS; do for s in $(seq 1 $K); do slot $g & pids="$pids $!"; sleep 2; done; done
wait $pids
echo "$(date '+%m-%d %T') q10 queue $Q finished" >> $O/progress.log
