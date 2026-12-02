#!/bin/bash
# exploratory regime map: usage regime.sh TAG 'CFGJSON'
cd /private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 290 python3 -I code/run_job.py --tag "$1" --cfg "$2" --seed 0 --n 3000 --arms mse,pw8,pw32,pw128,snr32,snr128 --out out/regime.jsonl $3 >> logs/regime_$1.log 2>&1
