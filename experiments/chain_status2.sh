#!/bin/bash
# chain_status2.sh: compact state of the 20610 chains (q10 f25 -> q12) and of q11 and the per-direction retry.  Lines: CHAIN <log line>, FAIL <n>, FAILLINE ..., Q11 <last summaries line>, Q11FAIL <n>, FLAG <name>.
P=${PROJECT}
O=$P/outputs/perturb
G=$P/outputs/tournament/co/gpu3
cat $O/q10_chain.log $O/q12_chain.log 2>/dev/null | sort -u | sed 's/^/CHAIN /'
fails=$(cat $O/q10_f25/progress.log $O/q12_main/progress.log $O/q12_lo/progress.log 2>/dev/null | grep -E ' rc=[1-9]')
echo "FAIL $(echo -n "$fails" | grep -c .)"
echo -n "$fails" | tail -n 3 | sed 's/^/FAILLINE /' | cut -c1-200
echo "Q11 $(tail -n 1 $G/q11_wait.log | cut -c1-120)"
echo "Q11FAIL $(grep -h -E 'ea_(mselr|snrlr)' $G/progress.log | grep -c -E 'rc=[1-9]')"
for f in Q10_RUN_DONE Q12_RUN_DONE; do [ -f $O/$f ] && echo "FLAG $f"; done
[ -f $P/outputs/omni/arch/PERDIR_B_RETRY_DONE ] && echo "FLAG PERDIR_B_RETRY_DONE"
grep -q Q11_WAIT_DONE $G/q11_wait.log && echo "FLAG Q11_WAIT_DONE"
exit 0
