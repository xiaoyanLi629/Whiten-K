# -*- coding: utf-8 -*-
"""make_fig_profile.py: appendix figure, how the cross-subject (cross-cell-line) predictable content is distributed over the variance ranks of the targets in the three datasets.
(a) correlation between the cross-subject prediction and the response along the principal components of each rank bin; (b) cumulative share of the cross-subject-predictable variance.
Read from perdir/perdir_all_b12.json (Algonauts, 4 folds) and perturb/spectra/within_{things,perturb}.json (spectra_within.py, 20 cells each: correlations on every inner fold with the
principal components of its other training rows; computing them from all training rows biases the low-variance directions below zero)."""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

POS = os.environ.get('RESULTS_DIR', 'results')                 # folder with the result files
OUT = os.environ.get('FIG_DIR', 'figs')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': 0.6})
BINS = ['1-5', '6-20', '21-64', '65-128', '129-256', '257-512', '513-1000']
prof = {}
for ds, fn in (('Perturb-seq', 'perturb/spectra/within_perturb.json'), ('THINGS', 'perturb/spectra/within_things.json')):
    d = json.load(open(POS + '/' + fn))
    prof[ds] = {'r_mean': np.array([np.mean([r['bins'][b]['r_own_basis'] for r in d]) for b in BINS]), 'yx_var_share': np.array([np.mean([r['bins'][b]['share_own_basis'] for r in d]) for b in BINS])}
a = json.load(open(POS + '/perdir/perdir_all_b12.json'))['mean_over_folds']['variance']['mean']
prof['Algonauts 2025'] = {'r_mean': np.array(a['r_yx_y']), 'yx_var_share': np.array(a['yx_var_share'])}
COL = {'Algonauts 2025': '#0072B2', 'THINGS': '#009E73', 'Perturb-seq': '#D55E00'}
MK = {'Algonauts 2025': 'o', 'THINGS': 's', 'Perturb-seq': '^'}
fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.0))
x = np.arange(len(BINS))
for ds, v in prof.items():
    axes[0].plot(x, v['r_mean'], marker=MK[ds], ms=3, lw=1.1, color=COL[ds], label=ds)
    axes[1].plot(x, np.cumsum(v['yx_var_share']), marker=MK[ds], ms=3, lw=1.1, color=COL[ds], label=ds)
axes[0].axhline(0, color='0.25', lw=0.6)
axes[0].set_ylabel('correlation of cross-source\nprediction and response')
axes[0].set_title('(a)', fontsize=7.5)
axes[1].set_title('(b)', fontsize=7.5)
axes[1].set_ylabel('cumulative share of\npredictable variance')
axes[1].set_ylim(0, 1.02)
for ax in axes:
    ax.set_xticks(x); ax.set_xticklabels(BINS, rotation=40, ha='right')
    ax.set_xlabel('principal-component rank')
    ax.tick_params(length=2.5, width=0.5)
    for s_ in ('top', 'right'):
        ax.spines[s_].set_visible(False)
axes[0].legend(frameon=False, fontsize=6, loc='upper right')
fig.tight_layout(pad=0.4, w_pad=0.8)
fig.savefig(OUT + '/fig_profile.pdf')
fig.savefig(OUT + '/fig_profile.png', dpi=220)
print('written', {k: [round(float(t), 3) for t in v['r_mean']] for k, v in prof.items()})
