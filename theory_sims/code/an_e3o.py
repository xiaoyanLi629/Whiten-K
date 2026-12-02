# -*- coding: utf-8 -*-
"""an_e3o.py: oracle-SNR directions (true predictability ordering) - gain versus K for several training-set sizes in world T.
Tests the second half of C3 directly: K* ~ #modes with predictability above c * d / n."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import synlib as S
from mkjobs_worlds import W
from ana_lib import SIM, load_rows, index, paired, summ, level, kstar

KS = [4, 8, 16, 32, 64, 128]
D = 384
rows = load_rows([SIM + '/out/E3o_T_*.jsonl'])
idx = index(rows)
cfg = S.get_cfg(**W['T'])
st = S.build_struct(cfg)
rho2 = st['rho2']
res = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
print('oracle-SNR-K gain over MSE (mean over seeds +- 95%% CI), world T, lr 1e-3')
for n, col in [(750, 'tab:purple'), (1500, 'tab:blue'), (3000, 'tab:green'), (6000, 'tab:orange')]:
    cell = idx.get(('E3o_T', n, 0.001))
    if not cell or 'mse' not in cell:
        continue
    g, c = [], []
    for K in KS:
        arm = 'orc%d' % K
        if arm in cell:
            d, _ = paired(cell, arm, 'mse', 'big')
            sm = summ(d)
            g.append(sm['mean']); c.append(sm['ci'])
        else:
            g.append(np.nan); c.append(np.nan)
    g = np.array(g); c = np.nan_to_num(np.array(c))
    if np.all(np.isnan(g)):
        continue
    ks = kstar(KS, g)
    res[n] = {'gain': g.tolist(), 'ci': c.tolist(), 'kstar_argmax': ks[0], 'kstar_parabola': ks[1], 'mse_big': level(cell, 'mse'), 'n_seeds': len(cell['mse'])}
    print('  n=%5d MSE r %.4f seeds %d | gains %s | K*(argmax %d, parabola %.1f)' % (n, level(cell, 'mse')['mean'], len(cell['mse']), ' '.join('%+.4f' % x for x in g), ks[0], ks[1]))
    ax[0].errorbar(KS, g, yerr=c, marker='o', capsize=2, color=col, label='n=%d' % n)
ax[0].axhline(0, color='k', lw=0.6); ax[0].set_xscale('log', base=2); ax[0].set_xlabel('K (oracle SNR directions)'); ax[0].set_ylabel('gain over MSE'); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
ax[0].set_title('world T: oracle-SNR gain vs K for several n', fontsize=9)
print('\n  predicted K_th(n; c) = #modes with rho2 > c*d/n (d=%d)' % D)
NS = [n for n in res if isinstance(n, int)]
KTH = {}
for c_ in [0.25, 0.5, 1.0, 2.0]:
    kth = {n: int((rho2 > c_ * D / n).sum()) for n in NS}
    KTH[str(c_)] = kth
    print('   c=%-4s K_th %s | observed K* (argmax) %s | parabola %s' % (c_, kth, {n: res[n]['kstar_argmax'] for n in NS}, {n: round(res[n]['kstar_parabola'], 1) for n in NS}))
res['K_th'] = KTH
# plot K* versus n and the predictions
ns = sorted(NS)
ax[1].plot(ns, [res[n]['kstar_argmax'] for n in ns], 'ko-', label='observed K* (argmax over grid)')
for c_, ls in [(0.5, ':'), (1.0, '--'), (2.0, '-.')]:
    ax[1].plot(ns, [max(KTH[str(c_)][n], 1) for n in ns], ls, label='#modes with rho2 > %g d/n' % c_)
ax[1].set_xscale('log'); ax[1].set_yscale('log'); ax[1].set_xlabel('n'); ax[1].set_ylabel('K'); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
ax[1].set_title('oracle-SNR K* versus the noise-floor prediction', fontsize=9)
plt.tight_layout()
plt.savefig(SIM + '/figs/fig6_oracle_n.png', dpi=130)
json.dump(res, open(SIM + '/out/results_E3o.json', 'w'), indent=1, default=float)
print('saved fig6_oracle_n.png, results_E3o.json')
