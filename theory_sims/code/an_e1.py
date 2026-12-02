# -*- coding: utf-8 -*-
"""an_e1.py: K sweep (b), SNR vs PW at the inner-validation best K, per-PC blocks (F1-like), basis quality, in the four main worlds."""
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ana_lib import SIM, load_rows, index, paired, summ, level, kstar, fmt

rows = load_rows([SIM + '/out/E1_*.jsonl'])
idx = index(rows)
WORLDS = ['T', 'P', 'S0', 'S2', 'Sx', 'J2', 'J3']
DESC = {'P': 'P: spec-literal (power-law rho2 0.5->0.01, alpha=1, coupled)', 'S0': 'S0: steep knee, alpha=1.5, coupled (rank corr 0.98)',
        'S2': 'S2: steep knee, alpha=1.5, partly decoupled (rank corr 0.42)', 'Sx': 'Sx: steep knee, alpha=1.5, decoupled (random order)',
        'T': 'T: THINGS-like world drawn from the random ensemble (steep knee, alpha=1, decoupled, V/M=1.2)',
        'J2': 'J2: steep knee, alpha=1.5, multiplicative jitter sd 2 on rho2', 'J3': 'J3: steep knee, alpha=1.5, multiplicative jitter sd 3 on rho2'}
PWK, SNK = [8, 16, 32, 64, 128, 256], [8, 16, 32, 64, 128]
out = {}
fig, axs = plt.subplots(2, 4, figsize=(19, 7.5), sharey=False)
for ax, w in zip(axs.ravel(), WORLDS):
    cell = idx.get(('E1_' + w, 3000, 0.001))
    if not cell:
        continue
    res = {'n_seeds': len(cell.get('mse', {})), 'mse_big': level(cell, 'mse'), 'mse_test800': level(cell, 'mse', 'test'), 'arms': {}}
    print('\n=== world %s  (%s)  seeds=%d  MSE big r %s  test800 r %s' % (w, DESC[w], res['n_seeds'], fmt(res['mse_big']), fmt(res['mse_test800'])))
    print('  %-8s %-22s %-22s %-22s %s' % ('arm', 'gain big (95% CI)', 'gain test800', 'gain vs clean signal', 'selected epochs'))
    for fam, Ks in [('pw', PWK), ('snr', SNK), ('orc', [8, 32, 128]), ('rnd', [8, 32, 128])]:
        gm, gl = [], []
        for K in Ks:
            arm = '%s%d' % (fam, K)
            if arm not in cell:
                gm.append(np.nan); gl.append(np.nan); continue
            d, seeds = paired(cell, arm, 'mse', 'big')
            d2, _ = paired(cell, arm, 'mse', 'test')
            d3, _ = paired(cell, arm, 'mse', 'big_rsig')
            ep = [cell[arm][s]['sel']['epoch'] for s in seeds]
            res['arms'][arm] = {'gain_big': summ(d), 'gain_test800': summ(d2), 'gain_sig': summ(d3), 'epochs': ep, 'diffs': d.tolist()}
            gm.append(summ(d)['mean']); gl.append(summ(d)['ci'])
            print('  %-8s %-22s %-22s %-22s %s' % (arm, fmt(summ(d)), fmt(summ(d2)), fmt(summ(d3)), ep))
        gl = np.nan_to_num(np.array(gl, float))
        if np.all(np.isnan(gm)):
            continue
        if fam in ('pw', 'snr'):
            ax.errorbar(Ks, gm, yerr=gl, marker='o', capsize=2, label=fam.upper(), color={'pw': 'tab:blue', 'snr': 'tab:red'}[fam])
        else:
            ax.errorbar(Ks, gm, yerr=gl, marker='s', ls='--', capsize=2, label={'orc': 'oracle SNR', 'rnd': 'random whitened'}[fam],
                        color={'orc': 'tab:green', 'rnd': 'tab:gray'}[fam])
        if fam == 'pw':
            res['kstar_pw'] = kstar(Ks, gm) if not np.all(np.isnan(gm)) else None
        if fam == 'snr':
            res['kstar_snr'] = kstar(Ks, gm) if not np.all(np.isnan(gm)) else None
    # K chosen by validation inside each seed (analogue of PW-Kcv / SNR-Kcv)
    seeds = sorted(cell.get('mse', {}))
    cv = {}
    for fam, Ks in [('pw', PWK), ('snr', SNK)]:
        vals = []
        for s in seeds:
            cand = [(cell['%s%d' % (fam, K)][s]['sel']['val'], cell['%s%d' % (fam, K)][s]['sel']['big'], K) for K in Ks if '%s%d' % (fam, K) in cell and s in cell['%s%d' % (fam, K)]]
            if cand:
                b = max(cand)
                vals.append((b[1] - cell['mse'][s]['sel']['big'], b[2]))
        cv[fam] = vals
    if cv['pw'] and cv['snr'] and len(cv['pw']) == len(cv['snr']):
        dpw = np.array([v[0] for v in cv['pw']]); dsn = np.array([v[0] for v in cv['snr']])
        res['cv'] = {'pw_cv_gain': summ(dpw), 'snr_cv_gain': summ(dsn), 'snr_minus_pw': summ(dsn - dpw), 'K_pw': [v[1] for v in cv['pw']], 'K_snr': [v[1] for v in cv['snr']]}
        print('  K chosen on validation: PWcv gain %s (K %s) | SNRcv gain %s (K %s) | SNRcv - PWcv %s' % (
            fmt(summ(dpw)), res['cv']['K_pw'], fmt(summ(dsn)), res['cv']['K_snr'], fmt(summ(dsn - dpw))))
    # per-PC blocks (F1-like): held-out correlation per target PC at the validation-selected epoch (big test set, noisy y)
    blocks = [(0, 5), (5, 20), (20, 64), (64, 128)]
    pcb = {}
    for arm in ['mse', 'pw32', 'pw128', 'snr32', 'snr128']:
        if arm not in cell:
            continue
        per = []
        for s, r in cell[arm].items():
            if 'pc_r' not in r:
                continue
            e = r['sel']['e_idx']
            v = np.array(r['pc_r'][e])
            per.append([v[a:b].mean() for a, b in blocks])
        if per:
            pcb[arm] = np.mean(per, 0).tolist()
    res['pc_blocks'] = pcb
    if 'mse' in pcb:
        print('  per-PC block mean r (PCs 1-5, 6-20, 21-64, 65-128), difference to MSE in brackets')
        for arm, v in pcb.items():
            print('    %-6s %s   [%s]' % (arm, np.round(v, 3).tolist(), np.round(np.array(v) - np.array(pcb['mse']), 3).tolist()))
    out[w] = res
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xscale('log', base=2)
    ax.set_title(w + ': MSE r=%.3f' % res['mse_big']['mean'], fontsize=10)
    ax.set_xlabel('K'); ax.grid(alpha=0.3)
axs[0, 0].set_ylabel('gain in test r over MSE (3200 test samples)')
axs[1, 0].set_ylabel('gain in test r over MSE (3200 test samples)')
axs[0, 0].legend(fontsize=8)
for ax_ in axs.ravel()[len(WORLDS):]:
    ax_.axis('off')
plt.tight_layout()
plt.savefig(SIM + '/figs/fig1_K_sweep.png', dpi=130)
json.dump(out, open(SIM + '/out/results_E1.json', 'w'), indent=1, default=float)
print('saved fig1_K_sweep.png and results_E1.json')
