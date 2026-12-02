#!/bin/bash
# things_launch.sh JOBS [SLOTS_PER_GPU]   (2026-11-29)
# Runs the THINGS jobs (q7) on this instance, one process per (source, subject, fold); the queue file lists one job per line:
#     source subject fold
# Arms, seeds, evaluation epochs and the per-source learning rates come from the environment (ARMS, SEEDS, EVAL_EPOCHS, LR_CLIPL, LR_DINOV2L).  Several instances may
# serve the same queue: a job is claimed by an atomic mkdir on the shared disk; the training script skips arms whose output exists.
# This script never shuts the instance down; idle_guard.sh does that once nothing is running.
P=${PROJECT}
PY=python3
C=$P/external_data/things_code
O=${OUT:-$P/outputs/things/q7}      # OUT overrides the output directory (a second learning-rate setting needs its own directory)
Q=$1; K=${2:-4}
mkdir -p $O/logs $O/claims
H=$(hostname | sed 's/host-//' | cut -c1-8)
NG=$(nvidia-smi -L | wc -l)
GPUS=${GPUS:-$(seq 0 $((NG - 1)))}
ARMS=${ARMS:-mse,pw8,pw16,pw32,pw64,pw128,pw256,snr8,snr16,snr32,snr64,snr128,snrw256,snr16p128,snr16p512,snr32p128,snr32p512}
SEEDS=${SEEDS:-0,1,2}
SPLIT=${SPLIT:-concept}              # concept (primary) or image (secondary split of the pre-registration)
LR_CLIPL=${LR_CLIPL:-1e-4}      # learning rate per source, from the inner-only pilot of 11-30 00:17 (pre-specification log)
LR_DINOV2L=${LR_DINOV2L:-1e-5}
EVAL_EPOCHS=${EVAL_EPOCHS:-2,4,6,8,10,15,20,30,40,60,80,100}
echo "$(date '+%m-%d %T') $H start things queue $Q: cards [$(echo $GPUS | tr '\n' ' ')] x $K slots, lr clipL $LR_CLIPL dinov2L $LR_DINOV2L, arms $ARMS" >> $O/progress.log
slot() {
  local g=$1
  while read -r source sub fold; do
    [ -z "$source" ] && continue
    case "$source" in \#*) continue;; esac
    tag=${source}_sub-${sub}_f${fold}
    case "$source" in clipL) LR=$LR_CLIPL;; dinov2L) LR=$LR_DINOV2L;; *) LR=1e-3;; esac
    mkdir $O/claims/$tag 2>/dev/null || continue
    echo "$H g$g $(date '+%m-%d %T')" > $O/claims/$tag/host
    ( cd $C && env CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 $PY things_train.py --parc $P/external_data/things_parc --feat $P/external_data/things_feat/${source}.npz \
        --source $source --subject $sub --fold $fold --out $O --arms $ARMS --seeds $SEEDS --lr $LR --split $SPLIT --eval-epochs $EVAL_EPOCHS --device cuda ) > $O/logs/$tag.log 2>&1
    rc=$?
    if [ $rc -ne 0 ]; then rm -f $O/claims/$tag/host; rmdir $O/claims/$tag; fi     # a failed job must not stay claimed (audit L1)
    echo "$(date '+%m-%d %T') $H g$g $tag rc=$rc $(tail -1 $O/logs/$tag.log | cut -c1-80)" >> $O/progress.log
  done < $C/queues/$Q.txt
}
pids=""
for g in $GPUS; do for s in $(seq 1 $K); do slot $g & pids="$pids $!"; sleep 2; done; done
wait $pids
echo "$(date '+%m-%d %T') $H things queue $Q finished" >> $O/progress.log
