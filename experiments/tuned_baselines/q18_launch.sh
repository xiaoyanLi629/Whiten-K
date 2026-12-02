#!/bin/bash
# q18_launch.sh (from q16_launch.sh: outputs/q16/ext, fair_train_ext.py) QUEUE GPU SLOTS   (2026-11-30; pre-specification log and 14:4x): fair-baseline cells (fair_train.py) of THINGS or Perturb-seq on one card.
# Queue lines: dataset source unit fold.  Claims by atomic mkdir (shared disk, several instances may serve one queue); a failed job releases its claim; the queue is read twice.
P=${PROJECT}
PY=python3
C=$P/external_data/perturb_code
O=$P/outputs/q16/ext
Q=$1; G=$2; K=${3:-1}
mkdir -p $O/logs $O/claims
H=$(hostname | sed 's/host-//' | cut -c1-8)
echo "$(date '+%m-%d %T') $H g$G start $Q x $K" >> $O/progress.log
slot() {
  local pass ds src unit fold tag rc
  for pass in 1 2; do
    while read -r ds src unit fold; do
      [ -z "$ds" ] && continue
      case "$ds" in \#*) continue;; esac
      tag=${ds}_${src}_${unit}_f${fold}
      [ -f $O/$tag.npz ] && continue
      mkdir $O/claims/$tag 2>/dev/null || continue
      echo "$H g$G $(date '+%m-%d %T')" > $O/claims/$tag/host
      ( cd $C && env CUDA_VISIBLE_DEVICES=$G OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY -I fair_train_ext.py --dataset $ds --source $src --unit $unit --fold $fold --out $O ) < /dev/null >> $O/logs/$tag.log 2>&1
      rc=$?
      if [ $rc -ne 0 ]; then rm -f $O/claims/$tag/host; rmdir $O/claims/$tag; sleep 60; fi
      echo "$(date '+%m-%d %T') $H g$G $tag rc=$rc $(tail -n 1 $O/logs/$tag.log | cut -c1-90)" >> $O/progress.log
    done < $C/queues/$Q.txt
  done
}
pids=""
for s in $(seq 1 $K); do slot & pids="$pids $!"; sleep 20; done
wait $pids
echo "$(date '+%m-%d %T') $H g$G queue $Q finished" >> $O/progress.log
