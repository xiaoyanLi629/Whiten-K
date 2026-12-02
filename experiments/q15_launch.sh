#!/bin/bash
# q15_launch.sh QUEUE [SLOTS_PER_GPU]   (2026-11-30; README q15): the block-wise rank-shuffled targets (README q15) on THINGS and Perturb-seq (full training rows, main epoch grid).
# Queue lines: dataset source unit fold.  Environment: OUT, LR_ESM2, LR_GENEPT, LR_CLIPL, LR_DINOV2L, EVAL_EPOCHS, SEEDS, ARMS_P, ARMS_T.  Claims by atomic mkdir; failed jobs release their claim.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=${OUT:?set OUT}
BLOCK=${BLOCK:?set BLOCK}
LR_ESM2=${LR_ESM2:?}; LR_GENEPT=${LR_GENEPT:?}; LR_CLIPL=${LR_CLIPL:?}; LR_DINOV2L=${LR_DINOV2L:?}
EVAL_EPOCHS=${EVAL_EPOCHS:-2,4,6,8,10,15,20,30,40,60,80,100}
SEEDS=${SEEDS:-0,1,2}
ARMS_P=${ARMS_P:-mse,pw8,pw16,pw32,pw64,pw128}
ARMS_T=${ARMS_T:-mse,pw8,pw16,pw32,pw64,pw128,pw256}
Q=$1; K=${2:-3}
mkdir -p $O/logs $O/claims $O/perturb $O/things
NG=$(nvidia-smi -L | wc -l)
GPUS=${GPUS:-$(seq 0 $((NG - 1)))}
echo "$(date '+%m-%d %T') $(hostname | sed 's/host-//' | cut -c1-8) start q15 queue $Q: lr esm2 $LR_ESM2 genept $LR_GENEPT clipL $LR_CLIPL dinov2L $LR_DINOV2L cards [$(echo $GPUS | tr '\n' ' ')] x $K slots" >> $O/progress.log
slot() {
  local g=$1
  while read -r ds src unit fold; do
    [ -z "$ds" ] && continue
    case "$ds" in \#*) continue;; esac
    tag=${ds}_${src}_${unit}_f${fold}
    mkdir $O/claims/$tag 2>/dev/null || continue
    echo "$(hostname) g$g $(date '+%m-%d %T')" > $O/claims/$tag/host
    if [ "$ds" = perturb ]; then
      case "$src" in esm2) LR=$LR_ESM2;; genept) LR=$LR_GENEPT;; *) echo "bad source"; continue;; esac
      ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I perturb_train_shufb.py --prep $P/external_data/perturb4/prep --source $src --line $unit --fold $fold \
          --out $O/perturb --arms $ARMS_P --seeds $SEEDS --lr $LR --eval-epochs $EVAL_EPOCHS --train-frac 1.0 --rank-shuffle 128 --shuffle-block $BLOCK ) < /dev/null >> $O/logs/$tag.log 2>&1
    else
      case "$src" in clipL) LR=$LR_CLIPL;; dinov2L) LR=$LR_DINOV2L;; *) echo "bad source"; continue;; esac
      ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY -I things_train_shufb.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/${src}.npz \
          --source $src --subject $unit --fold $fold --out $O/things --arms $ARMS_T --seeds $SEEDS --lr $LR --eval-epochs $EVAL_EPOCHS --train-frac 1.0 --rank-shuffle 128 --shuffle-block $BLOCK --device cuda ) < /dev/null >> $O/logs/$tag.log 2>&1
    fi
    rc=$?
    if [ $rc -ne 0 ]; then rm -f $O/claims/$tag/host; rmdir $O/claims/$tag; fi
    echo "$(date '+%m-%d %T') g$g $tag rc=$rc $(tail -n 1 $O/logs/$tag.log | cut -c1-80)" >> $O/progress.log
  done < $C/queues/$Q.txt
}
pids=""
for g in $GPUS; do for s in $(seq 1 $K); do slot $g & pids="$pids $!"; sleep 2; done; done
wait $pids
echo "$(date '+%m-%d %T') q15 queue $Q finished" >> $O/progress.log
