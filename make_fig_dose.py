# -*- coding: utf-8 -*-
"""make_fig_dose.py: dose-response figure of the block-wise rank shuffle (q15), from perturb/q15/q15_result.json (written by q15_analyze.py).
(a) Perturb-seq: gain of PW-128 over MSE (percent of the MSE score of the same task) and the MSE score against the block size B (B = 1: original task, B = 128: full permutation of q14);
(b) THINGS: the same for PW-32 and PW-128.  Intervals: 95% paired cluster bootstrap."""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

POS = os.environ.get('RESULTS_DIR', 'results')                 # folder with the result files
OUT = os.environ.get('FIG_DIR', 'figs')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 7, 'pdf.fonttype': 42, 'axes.linewidth': 0.6})
BL, OR, GR = '#0072B2', '#D55E00', '#555555'
q = json.load(open(POS + '/perturb/q15/q15_result.json'))
B = q['perturb']['doses']
fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.0))
LB = '#56B4E9'
ax = axes[0]
r = q['perturb']
m = np.array([r['mse_score'][str(b)] for b in B])
p = np.array([r['mse_score'][str(b)] + r['gain'][str(b)]['128']['g'] for b in B])
ax.plot(B, m, marker='o', ms=3, lw=1.2, color=GR, label='MSE')
ax.plot(B, p, marker='s', ms=3, lw=1.2, color=BL, label='PW-128')
ax.set_xscale('log', base=2); ax.set_xticks(B); ax.set_xticklabels([str(b) for b in B])
ax.set_ylim(0, 0.25)
ax.set_xlabel('block size $B$ of the rank shuffle'); ax.set_ylabel('score (mean $r$)')
ax.legend(frameon=False, fontsize=6, loc='upper right')
ax.set_title('(a) Perturb-seq: scores', fontsize=7.5)
ax = axes[1]
r = q['things']
for K, col, mk in ((32, LB, '^'), (128, BL, 's')):
    g = np.array([1e3 * r['gain'][str(b)][str(K)]['g'] for b in B])
    lo = np.array([1e3 * r['gain'][str(b)][str(K)]['ci'][0] for b in B])
    hi = np.array([1e3 * r['gain'][str(b)][str(K)]['ci'][1] for b in B])
    ax.fill_between(B, lo, hi, color=col, alpha=0.16, linewidth=0)
    ax.plot(B, g, marker=mk, ms=3, lw=1.2, color=col, label='PW-%d' % K)
ax.axhline(0, color='0.25', lw=0.6)
ax.set_xscale('log', base=2); ax.set_xticks(B); ax.set_xticklabels([str(b) for b in B])
ax.set_xlabel('block size $B$ of the rank shuffle'); ax.set_ylabel(r'PW-$K$ minus MSE ($\times10^{-3}$)')
ax.legend(frameon=False, fontsize=6, loc='lower right')
ax.set_title('(b) THINGS: gain', fontsize=7.5)
for a in axes:
    a.tick_params(length=2.5, width=0.5)
    for s_ in ('top', 'right'):
        a.spines[s_].set_visible(False)
fig.tight_layout(pad=0.4, w_pad=1.0)
fig.savefig(OUT + '/fig_dose.pdf')
fig.savefig(OUT + '/fig_dose.png', dpi=220)
print('written')
