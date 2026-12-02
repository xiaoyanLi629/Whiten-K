# -*- coding: utf-8 -*-
"""an_misc.py: training-length effect (F4), basis quality (F5), learning-rate scan (d / F3 / C4), alpha scan (e), negative controls."""
import glob
import json
import sys

sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim/code')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import synlib as S
from mkjobs_worlds import W
from ana_lib import SIM, load_rows, index, paired, summ, level, kstar, fmt

OUT = {}
rows = load_rows([SIM + '/out/E*.jsonl'])
idx = index(rows)


def report(title):
    print('\n' + '=' * 8 + ' ' + title)


# ------------------------------------------------------------------ F4: effect of training longer (epoch 13 -> 20), all worlds of E1
report('F4: change of the test r (epoch-wise refit with the lambda best at that epoch) from epoch 13 to epoch 20, mean over seeds (+-95% CI)')
OUT['F4'] = {}
for w in ['T', 'P', 'S0', 'S2', 'Sx', 'J2']:
    cell = idx.get(('E1_' + w, 3000, 0.001))
    if not cell:
        continue
    OUT['F4'][w] = {}
    line = []
    for arm in ['mse', 'pw32', 'pw128', 'pw256', 'snr32', 'snr128']:
        if arm not in cell:
            continue
        d = []
        for s, r in cell[arm].items():
            ep = r['eval_epochs']
            d.append(r['big_r'][ep.index(20)] - r['big_r'][ep.index(13)])
        sm = summ(d)
        OUT['F4'][w][arm] = sm
        line.append('%s %s' % (arm, fmt(sm)))
    print('  %-3s %s' % (w, ' | '.join(line)))

# ------------------------------------------------------------------ F5-like: quality of the estimated bases
report('basis quality: share of the planted predictable variance inside the K-dim subspace (cap), and overlap of the SNR subspace with the PCs')
OUT['bases'] = {}
for w in ['P', 'S0', 'S2', 'Sx', 'T']:
    cfg = S.get_cfg(**W[w])
    key = S.cfg_key(cfg)
    ds = []
    for s in range(4):
        f = '%s/bases/diag_%s_s%d_n3000.json' % (SIM, key, s)
        try:
            ds.append(json.load(open(f)))
        except Exception:
            pass
    if not ds:
        continue
    row = {}
    for K in ['8', '16', '32', '64', '128']:
        row[K] = dict(cap_pw=np.mean([d[K]['cap_pw'] for d in ds]), cap_snr=np.mean([d[K]['cap_snr'] for d in ds]), cap_best=np.mean([d[K]['cap_best_modes'] for d in ds]),
                      ov_snr_pc=np.mean([d['snr_pc_overlap'][K] for d in ds]), ov_pred_snr=np.mean([d[K]['ov_pred_snr'] for d in ds]), ov_pred_pw=np.mean([d[K]['ov_pred_pw'] for d in ds]))
    row['xlam'] = [d['xlam'] for d in ds]
    row['snr_mu_top'] = np.mean([d['snr_mu'][:5] for d in ds], 0).tolist()
    OUT['bases'][w] = row
    print('  world %s (%d seeds), cross-subject ridge lambda %s, mean top-5 SNR mu %s' % (w, len(ds), row['xlam'], np.round(row['snr_mu_top'], 3).tolist()))
    for K in ['8', '16', '32', '64', '128']:
        r = row[K]
        print('    K=%-4s capture of planted signal: PW %.3f  SNR %.3f  (best K whole modes %.3f) | SNR-PC overlap %.3f (chance %.3f) | overlap with the K most predictable modes: SNR %.3f PW %.3f' % (
            K, r['cap_pw'], r['cap_snr'], r['cap_best'], r['ov_snr_pc'], int(K) / 1000, r['ov_pred_snr'], r['ov_pred_pw']))

# ------------------------------------------------------------------ learning-rate scan
report('learning-rate scan: selected test r (3200 samples) by arm and lr; seeds 0,1 only (lr 1e-4 only seed 0)')
OUT['lr'] = {}
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
for ai, w in enumerate(['S0', 'T']):
    OUT['lr'][w] = {}
    ax = axs[ai]
    for arm, col in [('mse', 'k'), ('pw32', 'tab:blue'), ('pw128', 'tab:cyan'), ('snr32', 'tab:red'), ('snr128', 'tab:orange')]:
        xs, ys, es = [], [], []
        for lr in [1e-4, 3e-4, 1e-3, 3e-3]:
            cell = idx.get(('E5_' + w, 3000, lr)) or idx.get(('E1_' + w, 3000, lr)) or idx.get(('E2_' + w, 3000, lr))
            if not cell or arm not in cell:
                continue
            seeds = [s for s in sorted(cell[arm]) if s <= 1]
            v = [cell[arm][s]['sel']['big'] for s in seeds]
            if not v:
                continue
            xs.append(lr); ys.append(np.mean(v)); es.append(np.std(v, ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
            OUT['lr'][w].setdefault(arm, {})[str(lr)] = dict(mean=float(np.mean(v)), n=len(v), epochs=[cell[arm][s]['sel']['epoch'] for s in seeds])
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker='o', color=col, label=arm, capsize=2)
            rel = (max(ys) - min(ys)) / np.mean(ys)
            print('  %-3s %-7s r by lr %s | spread (max-min)/mean = %.3f, absolute spread %.4f' % (w, arm, ' '.join('%g:%.4f' % (x, y) for x, y in zip(xs, ys)), rel, max(ys) - min(ys)))
            OUT['lr'][w][arm]['rel_spread'] = float(rel); OUT['lr'][w][arm]['abs_spread'] = float(max(ys) - min(ys))
    ax.set_xscale('log'); ax.set_xlabel('learning rate'); ax.set_ylabel('selected test r'); ax.set_title('world %s' % w, fontsize=10); ax.grid(alpha=0.3)
    if ai == 0:
        ax.legend(fontsize=7)
axs[2].axis('off')
plt.tight_layout()
plt.savefig(SIM + '/figs/fig5_lr.png', dpi=130)

# ------------------------------------------------------------------ alpha scan and flat control
report('alpha scan (spectral steepness): gain over MSE (selected test r) per world and alpha; the alpha of the E1 world (S0: 1.5, T: 1.0) comes from E1, others from E6')
OUT['alpha'] = {}
for w in ['S0', 'T']:
    OUT['alpha'][w] = {}
    for al in [0.0, 0.5, 1.0, 1.5]:
        base_alpha = 1.5 if w == 'S0' else 1.0       # alpha of the E1 world
        cell = idx.get(('E1_' + w, 3000, 0.001)) if al == base_alpha else idx.get(('E6_%s_a%g' % (w, al), 3000, 0.001))
        if not cell or 'mse' not in cell:
            continue
        seeds0 = sorted(cell['mse'])
        rec = {'mse': level(cell, 'mse')}
        line = ['MSE r %.4f (n=%d)' % (rec['mse']['mean'], rec['mse']['n'])]
        for arm in ['pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256', 'snr32', 'snr128']:
            if arm in cell:
                d, _ = paired(cell, arm, 'mse', 'big')
                rec[arm] = summ(d)
                line.append('%s %s' % (arm, fmt(summ(d))))
        OUT['alpha'][w][str(al)] = rec
        print('  world %s alpha %.1f: %s' % (w, al, ' | '.join(line)))

# ------------------------------------------------------------------ negative controls
report('negative controls: gain over MSE (selected test r)')
OUT['controls'] = {}
for tag, desc in [('E7_EQ', 'equal predictability rho2=0.2 for all modes (alpha 1.0)'), ('E7_R24', 'only 24 planted modes (rest is isotropic noise), coupled'), ('E7_R24d', 'only 24 planted modes, decoupled order of predictability')]:
    cell = idx.get((tag, 3000, 0.001))
    if not cell or 'mse' not in cell:
        continue
    rec = {'mse': level(cell, 'mse')}
    line = ['MSE r %.4f (seeds %d)' % (rec['mse']['mean'], rec['mse']['n'])]
    for arm in ['pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256', 'snr8', 'snr16', 'snr32', 'snr64', 'snr128']:
        if arm in cell:
            d, _ = paired(cell, arm, 'mse', 'big')
            rec[arm] = summ(d)
            line.append('%s %s' % (arm, fmt(summ(d))))
    OUT['controls'][tag] = rec
    print('  %s [%s]\n     %s' % (tag, desc, '\n     '.join(line)))
json.dump(OUT, open(SIM + '/out/results_misc.json', 'w'), indent=1, default=float)
plt.close('all')
print('saved results_misc.json, fig5_lr.png')
