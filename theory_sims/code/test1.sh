cd /private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim
OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 timeout 290 python3 -I code/run_job.py --tag $1 --cfg "$2" --seed 0 --n 3000 --epochs 60 --arms $3 --out out/test1.jsonl
