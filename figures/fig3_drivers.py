# -*- coding: utf-8 -*-
"""fig3_drivers.py: Figure 3 of the paper, "What drives the gain".
A  movie data: additive composition of the mean parcel correlation by principal-component rank band, and the waterfall of the gain over MSE (perdir/perdir_all_b12.json);
B  change of the correlation along the components (same file);  C  change of the predicted amplitude (same file);
D  training-set size (perturb/q10);  E  K-wide head against the full-width head (perturb/q13, q17);  F  shuffled variance ranks (perturb/q14).
(The cortical maps of the rank bands are in the appendix figure, fig_app_maps.py.)"""
import json

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Rectangle

from figstyle import (C_MSE, C_NEG, C_PW, C_SHUF, C_SNR, INK, MUTED, POS, SEQ3, card, clean, lighten, plt, save, tag)



def L(p):
    return json.load(open(POS / p))


pd = L('perdir/perdir_all_b12.json')['mean_over_folds']
at = pd['attribution']
bins = [b.replace('-', '–') for b in at['bins']]
nb = len(bins)
x = np.arange(nb)
FAM = (('pw', C_PW, 'PW-128', 'o'), ('snr', C_SNR, 'SNR-128', 's'))

W, H = 6.75, 3.25
R = 4.28 / H
RB = R * 0.96                                                                  # the lower row, slightly compressed                                                                   # the layout was drawn for a 4.28 in figure with a row of maps that now lives in the appendix
yt = lambda y: 1 - (1 - y) * R
yb = lambda y: y * RB
fig = plt.figure(figsize=(W, H))
card(fig, 0.0, yt(0.668), 1.0, 1.0)
card(fig, 0.0, 0.0, 0.358, yb(0.426))
card(fig, 0.370, 0.0, 0.672, yb(0.426))
card(fig, 0.684, 0.0, 1.0, yb(0.426))


def style(ax, grid='y'):
    ax.set_facecolor('none')
    clean(ax, grid=grid)


def rank_axis(ax):
    ax.set_xticks(x)
    ax.set_xticklabels(bins, rotation=38, ha='right', rotation_mode='anchor', fontsize=5.4)
    ax.tick_params(axis='x', pad=1.5)
    ax.axvspan(-0.5, 3.5, color='#FFE7BF', alpha=0.45, lw=0, zorder=0)
    ax.set_xlim(-0.55, nb - 0.45)


# ================================================================================================ A composition and waterfall
tag(fig, 0.008, yt(0.990), 'A', 'Movie fMRI: where the correlation and the gain come from')
fig.text(0.992, yt(0.9855), 'bands of principal-component rank of the response; shaded: the 128 directions covered by the loss', fontsize=5.4, ha='right', va='top', color=MUTED)
ax = fig.add_axes([0.052, yt(0.752), 0.092, 0.165 * R])
band_cols = [matplotlib.colormaps['YlGnBu_r'](v) for v in np.linspace(0.05, 0.80, nb)]
for i, m in enumerate(('mse', 'pw', 'snr')):
    v = np.array(at['models'][m])
    bot = 0.0
    for b_ in range(nb):
        ax.bar(i, v[b_], 0.70, bottom=bot, color=band_cols[b_], edgecolor='white', linewidth=0.3)
        if b_ < 3:
            ax.text(i, bot + v[b_] / 2, f'{v[b_]:.3f}'.lstrip('0'), ha='center', va='center', fontsize=4.4, color='white' if b_ < 2 else INK)
        bot += v[b_]
    ax.text(i, bot + 0.006, f'{bot:.3f}'.lstrip('0'), ha='center', va='bottom', fontsize=5.0, fontweight='bold', color=(C_MSE, C_PW, C_SNR)[i])
ax.set_xticks(range(3))
ax.set_xticklabels(['MSE', 'PW', 'SNR'], fontsize=5.4)
ax.set_ylim(0, 0.36)
ax.set_yticks([0, 0.1, 0.2, 0.3])
ax.set_ylabel('mean parcel $r$')
style(ax, grid=None)
hb = [Rectangle((0, 0), 1, 1, fc=band_cols[b_], ec='none', label=bins[b_]) for b_ in range(nb)]
fig.legend(handles=hb, loc='upper left', bbox_to_anchor=(0.150, yt(0.925)), frameon=False, fontsize=4.9, handlelength=0.9, handleheight=0.7, labelspacing=0.22, borderaxespad=0, title='rank band',
           title_fontsize=5.0)

ax = fig.add_axes([0.283, yt(0.752), 0.205, 0.165 * R])
tot = {}
for fam, col, lab, mk in FAM:
    d = at['diff'][f'{fam}_minus_mse']
    v = 1e3 * np.array(d['mean'])
    cum = np.concatenate([[0], np.cumsum(v)])
    off = -0.21 if fam == 'pw' else 0.21
    for f_ in d['per_fold']:
        ax.plot(x + off, 1e3 * np.cumsum(f_), color=lighten(col, 0.45), lw=0.5, zorder=2)
    for b_ in range(nb):
        neg = v[b_] < 0
        ax.bar(b_ + off, v[b_], 0.38, bottom=cum[b_], color=col if not neg else 'white', edgecolor=col, linewidth=0.6, hatch='////' if neg else None, zorder=3)
        if b_ < nb - 1:
            ax.plot([b_ + off + 0.19, b_ + 1 + off - 0.19], [cum[b_ + 1]] * 2, color=col, lw=0.5, zorder=3)
    tot[fam] = cum[-1]
    ax.plot([nb - 1 + off + 0.19, nb + 0.25], [cum[-1]] * 2, color=col, lw=0.5, ls=(0, (2, 1.5)), zorder=3)
    ax.text(nb + 0.3, cum[-1], f'{cum[-1]:+.1f}', color=col, fontsize=5.4, fontweight='bold', va='bottom' if fam == 'snr' else 'top', ha='left')
ax.axhline(0, color=INK, lw=0.6, zorder=1)
rank_axis(ax)
ax.set_xlim(-0.55, nb + 1.45)
ax.set_ylim(-8.5, 13.5)
ax.set_ylabel(r'cumulative gain in $r$ ($\times10^{-3}$)', fontsize=5.8)
ax.set_title('waterfall of the gain over MSE', fontsize=6.2, pad=3)
ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=C_PW, ec=C_PW, label='PW-128'), Rectangle((0, 0), 1, 1, fc=C_SNR, ec=C_SNR, label='SNR-128'),
                   Rectangle((0, 0), 1, 1, fc='white', ec=MUTED, hatch='////', label='negative step')], frameon=False, fontsize=5.0, loc='lower right', handlelength=1.0, labelspacing=0.2,
          borderaxespad=0.1)
style(ax)
print('totals of the decomposition (x1e3)', {k: round(float(v), 2) for k, v in tot.items()})


def change_panel(rect, letter, title, key, ylabel, ylim, level_lim, level_ticks, scale, level_label, fmt):
    """Lollipops: change from MSE to PW-128 / SNR-128 in every rank band; grey bars (right axis): level under MSE."""
    tag(fig, rect[0] - 0.052, yt(0.948), letter, title, size=8.6)
    ax = fig.add_axes([rect[0], yt(rect[1]), rect[2], rect[3] * R])
    grp = pd[key]['groups']
    idx = [grp.index(b_) for b_ in at['bins']]
    M = {m: np.array(pd[key]['models'][m])[idx] for m in ('mse', 'pw', 'snr')}
    ax2 = ax.twinx()
    ax2.bar(x, M['mse'], 0.86, color='#C3C8D0', alpha=0.55, zorder=0, lw=0)
    ax2.set_ylim(*level_lim)
    ax2.set_yticks(level_ticks)
    ax2.tick_params(axis='y', labelsize=4.9, colors=MUTED, length=1.5, pad=1)
    ax2.set_ylabel(level_label, fontsize=5.1, color=MUTED, labelpad=1.5)
    for s_ in ('top', 'left'):
        ax2.spines[s_].set_visible(False)
    ax2.spines['right'].set_color('#C3C8D0')
    ax.set_zorder(ax2.get_zorder() + 1)
    for fam, col, lab, mk in FAM:
        v = scale * (M[fam] - M['mse'])
        off = -0.17 if fam == 'pw' else 0.17
        ax.vlines(x + off, 0, v, color=[col if t >= 0 else C_NEG for t in v], lw=1.1, zorder=3)
        if 'diff' in pd[key]:
            for f_ in pd[key]['diff'][f'{fam}_minus_mse']['per_fold']:
                ax.plot(x + off, scale * np.array(f_)[idx], 'o', ms=1.2, color=lighten(col, 0.35), mew=0, zorder=4)
        ax.plot(x + off, v, mk, ms=3.2, mfc=col, mec='white', mew=0.6, zorder=5, label=lab)
        print(key, fam, 'change', [fmt.format(t) for t in v])
    ax.axhline(0, color=INK, lw=0.6)
    rank_axis(ax)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=5.8)
    style(ax)
    ax.patch.set_alpha(0)
    return ax


ax = change_panel([0.566, 0.752, 0.150, 0.150], 'B', 'Accuracy along the directions', 'unit_pca', r'change in $r$ ($\times10^{-3}$)', (0, 62), (0, 0.62), [0, 0.2, 0.4], 1e3,
                  'level under MSE', '{:+.1f}')
ax.legend(frameon=False, fontsize=5.0, loc='upper right', handlelength=0.8, labelspacing=0.2, borderaxespad=0.0, handletextpad=0.3)
change_panel([0.812, 0.752, 0.150, 0.150], 'C', 'Predicted amplitude', 'amplitude_unit_pca', 'change in s.d. ratio', (-0.12, 0.24), (-0.75, 1.5), [0, 0.5, 1.0, 1.5], 1.0,
             'level under MSE', '{:+.3f}')

# ================================================================================================ E training-set size
tag(fig, 0.008, yb(0.416), 'D', 'Training-set size')
fig.text(0.350, yb(0.4115), 'top: best $K$, 90% interval', fontsize=5.2, ha='right', va='top', color=MUTED)
q10 = L('perturb/q10/q10_result_noextra.json')
for i, (ds, name) in enumerate((('things', 'THINGS'), ('perturb', 'Perturb-seq'))):
    ax = fig.add_axes([0.062 + 0.158 * i, yb(0.082), 0.128, 0.198 * RB])
    q = q10[ds]
    Ks = q['K']
    for (f, lab), col in zip((('f25', '$n/4$'), ('f50', '$n/2$'), ('f100', '$n$')), SEQ3):
        g = np.array([1e3 * q['gain'][f][str(K)]['g'] for K in Ks])
        lo = np.array([1e3 * q['gain'][f][str(K)]['ci'][0] for K in Ks])
        hi = np.array([1e3 * q['gain'][f][str(K)]['ci'][1] for K in Ks])
        ax.fill_between(Ks, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(Ks, g, color='white', lw=2.2)
        ax.plot(Ks, g, color=col, lw=1.2, marker='o', ms=2.6, mec='white', mew=0.5, label=lab)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale('log', base=2)
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks], fontsize=5.0)
    ax.minorticks_off()
    ax.set_xlim(Ks[0] / 1.35, Ks[-1] * 1.35)
    tr = ax.get_xaxis_transform()
    ax.add_patch(Rectangle((0, 1.035), 1, 0.225, transform=ax.transAxes, fc='white', ec='none', alpha=0.75, clip_on=False, zorder=1))
    for j, ((f, lab), col) in enumerate(zip((('f25', '$n/4$'), ('f50', '$n/2$'), ('f100', '$n$')), SEQ3)):
        ks = q['kstar_parabola'][f]
        yy = 1.215 - 0.068 * j
        ax.plot(ks['ci'], [yy, yy], color=col, lw=1.7, transform=tr, clip_on=False, solid_capstyle='round', zorder=4)
        ax.plot(ks['point'], yy, 'o', ms=2.7, mfc='white', mec=col, mew=0.8, transform=tr, clip_on=False, zorder=5)
    ax.text(0.5, 1.30, name, transform=ax.transAxes, fontsize=6.0, ha='center', va='bottom')
    ax.set_xlabel('$K$', labelpad=1)
    if i == 0:
        ax.set_ylabel(r'PW-$K$ $-$ MSE  ($\Delta r\times10^{-3}$)', fontsize=5.8)
    else:
        ax.legend(frameon=False, fontsize=5.0, loc='lower left', ncol=1, handlelength=1.2, labelspacing=0.15, borderaxespad=0.2, title='training rows', title_fontsize=4.9)
    style(ax)

# ================================================================================================ F output head
tag(fig, 0.378, yb(0.416), 'E', '$K$-wide head minus full-width head')
q13, q17 = L('perturb/q13/q13_result.json'), L('q17/q17_summary.json')
rows = []
for ds, name, col in (('things', 'THINGS', C_PW), ('perturb', 'Perturb-seq', C_SHUF)):
    rows.append((name, None, None, None, col))
    for K in q13[ds]['K']:
        c = q13[ds]['settings']['main']['wo_minus_pw'][str(K)]
        rows.append((f'$K$ = {K}', 1e3 * c['d'], 1e3 * c['ci'][0], 1e3 * c['ci'][1], col))
rows.append(('Movie fMRI, $K$ = 128', None, None, None, C_SNR))
for f, nm in (('5', 'Friends S6'), ('7', 'Life + Figures'), ('2', 'Friends S3'), ('8', 'Bourne + Wolf')):
    v = q17['pwf']['pwf_vs_pw'][f]
    rows.append((nm, -1e3 * v['diff'], -1e3 * v['ci'][1], -1e3 * v['ci'][0], C_SNR))
ax = fig.add_axes([0.498, yb(0.082), 0.160, 0.285 * RB])
for i, (lab, d, lo, hi, col) in enumerate(rows):
    if d is None:
        ax.text(-0.02, i, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=5.4, fontweight='bold', color=col)
        continue
    if i % 2:
        ax.axhspan(i - 0.5, i + 0.5, color='white', alpha=0.6, lw=0, zorder=0)
    sig = lo > 0 or hi < 0
    ax.plot([lo, hi], [i, i], color=col, lw=1.1, solid_capstyle='round', zorder=3)
    ax.plot(d, i, 'o', ms=3.0, mfc=col if sig else 'white', mec=col, mew=0.8, zorder=4)
    ax.text(-0.02, i, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=5.0, color=INK)
ax.axvline(0, color=INK, lw=0.6, zorder=2)
ax.set_ylim(len(rows) - 0.5, -0.6)
ax.set_yticks([])
ax.set_xlim(-16, 3)
ax.set_xticks([-15, -10, -5, 0])
ax.set_xlabel(r'$\Delta r\times10^{-3}$', labelpad=1)
ax.spines['left'].set_visible(False)
style(ax, grid='x')

# ================================================================================================ G rank shuffle
tag(fig, 0.692, yb(0.416), 'F', 'Variance ranks shuffled')
q14 = L('perturb/q14/q14_result.json')
for i, (ds, name) in enumerate((('things', 'THINGS'), ('perturb', 'Perturb-seq'))):
    ax = fig.add_axes([0.742 + 0.133 * i, yb(0.082), 0.108, 0.262 * RB])
    r = q14[ds]
    Ks = r['K']
    Y = {}
    for key, col in (('orig', C_PW), ('shuf', C_SHUF)):
        y = np.array([r['gain_pct'][key][str(K)]['g'] for K in Ks])
        lo = np.array([r['gain_pct'][key][str(K)]['ci'][0] for K in Ks])
        hi = np.array([r['gain_pct'][key][str(K)]['ci'][1] for K in Ks])
        Y[key] = y
        ax.fill_between(Ks, lo, hi, color=col, alpha=0.16, lw=0)
        ax.plot(Ks, y, color='white', lw=2.2)
        ax.plot(Ks, y, color=col, lw=1.2, marker='o' if key == 'orig' else 'D', ms=2.6, mec='white', mew=0.5)
    ax.annotate('', xy=(Ks[-1], Y['shuf'][-1]), xytext=(Ks[-1], Y['orig'][-1]), arrowprops=dict(arrowstyle='-|>,head_length=0.35,head_width=0.2', color=INK, lw=0.7, shrinkA=2.5, shrinkB=2.5))
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xscale('log', base=2)
    ax.set_xticks(Ks)
    ax.set_xticklabels([str(k) for k in Ks], fontsize=5.0, rotation=0)
    ax.minorticks_off()
    ax.set_xlim(Ks[0] / 1.35, Ks[-1] * 1.5)
    ax.set_ylim(-13, 27)
    ax.set_title(name, fontsize=6.0, pad=2.5)
    ax.set_xlabel('$K$', labelpad=1)
    if i == 0:
        ax.set_ylabel('PW-$K$ gain (% of MSE)', fontsize=5.8)
    else:
        ax.set_yticklabels([])
        ax.text(11, 19.5, 'shuffled', color=C_SHUF, fontsize=5.4, fontweight='bold', ha='left', va='bottom', rotation=14)
        ax.text(9, -3.2, 'original', color=C_PW, fontsize=5.4, fontweight='bold', ha='left', va='top')
    style(ax)
save(fig, 'fig3_drivers')
