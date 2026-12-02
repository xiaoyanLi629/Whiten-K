cd /private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 295 python3 -I code/run_job.py --tag $1 --cfg "$2" --seed 0 --n $3 --epochs $4 --arms $5 --out out/pilot_big.jsonl
