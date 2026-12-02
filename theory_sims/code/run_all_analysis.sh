#!/bin/bash
# runs every analysis script and stores the printed tables in sim/logs/analysis_*.log
cd /private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python3 -I code/an_e1.py   > logs/analysis_E1.log 2>&1
python3 -I code/an_e2.py   > logs/analysis_E2.log 2>&1
python3 -I code/an_e3.py T > logs/analysis_E3_T.log 2>&1
python3 -I code/an_e3o.py  > logs/analysis_E3o.log 2>&1
python3 -I code/an_e9.py   > logs/analysis_E9.log 2>&1
python3 -I code/an_misc.py > logs/analysis_misc.log 2>&1
python3 -I code/an_basis.py > logs/analysis_basis.log 2>&1
python3 -I code/an_heur.py > logs/analysis_heur.log 2>&1
python3 -I code/make_summary.py > logs/analysis_summary.log 2>&1
echo analysis-done
