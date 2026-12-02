#!/bin/bash
# chain_status.sh: compact state of the extra-instance chain (read on the shared disk).  Prints: CHAIN lines (sorted chain logs), then FAIL <n> <last failing lines>, DONE <n>, FLAG <name>.
O=${PROJECT}/outputs/perturb
cat $O/pro_e_chain.log $O/q13_chain.log $O/q14_chain.log $O/q10b_chain.log 2>/dev/null | sort -u | sed 's/^/CHAIN /'
fails=$(cat $O/q13_*/progress.log $O/q14_main/progress.log $O/q10b_*/progress.log 2>/dev/null | grep -E ' rc=[1-9]')
echo "FAIL $(echo -n "$fails" | grep -c .)"
echo -n "$fails" | tail -n 3 | sed 's/^/FAILLINE /' | cut -c1-200
echo "DONE $(cat $O/q13_*/progress.log $O/q14_main/progress.log $O/q10b_*/progress.log 2>/dev/null | grep -c ' rc=0')"
ls $O/PRO_E_CHAIN_DONE 2>/dev/null | sed 's/^/FLAG /'
