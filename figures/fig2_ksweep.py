# -*- coding: utf-8 -*-
"""fig2_ksweep.py: Figure 2 of the paper.  A: gain over MSE against K on the three settings (initial comparisons, fixed learning rates), in percent of the MSE score, with the spread over
units.  B: movie data, SNR-K minus MSE on the inflated cortex.  C: gain and share of improved parcels by functional network and K.  D: gain by network for every subject (K = 128).
Sources: data/figdata.npz, figdata2.npz (per-parcel correlations), data/figdata3.json (per-cell scores), q5 comparison files, q7 / q8 pooled results."""
import json

import matplotlib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from figstyle import (C_MSE, C_PW, C_SNR, DIV, GRIDC, HERE, INK, MUTED, NET_COL, NET_SHORT, POS, Data, card, cbar, clean, fan, plt, save, tag)
from surf_hd import HD, place

D, H3 = Data(), HD()
Z2 = np.load(HERE / 'data/figdata2.npz', allow_pickle=False)
M2 = {f: [str(m) for m in Z2[f'models_f{f}']] for f in (5, 7, 2, 8)}
CELLS = json.load(open(HERE / 'data/figdata3.json'))['cells']
FOLDS, KS = (5, 7, 2, 8), (32, 64, 128, 256, 512)
net = D.net
FAM = (('pw', C_PW, 'o', 'PW-$K$'), ('snr', C_SNR, 's', 'SNR-$K$'))


def L(p):
    return json.load(open(POS / p))


def rmap(model, f):
    if model in ('mse12', 'pw128', 'snr128'):
        return D.z[f'r_f{f}'][D.models[f].index(model)].astype(float)
    return Z2[f'r_f{f}'][M2[f].index(model)].astype(float)


def arm(fam, K):
    return f'{fam}128' if K == 128 else f'{fam}k{K}'


# ------------------------------------------------------------------------------------------------ movie data
unit, foldv, G = {}, {}, {}
for fam, *_ in FAM:
    unit[fam] = np.zeros((16, len(KS)))
    foldv[fam] = np.zeros((4, len(KS), 3))
    for c, K in enumerate(KS):
        G[fam, K] = np.mean([rmap(arm(fam, K), f) - rmap('mse12', f) for f in FOLDS], 0)                     # (S, P)
        for i, f in enumerate(FOLDS):
            a, m = rmap(arm(fam, K), f), rmap('mse12', f)
            unit[fam][4 * i:4 * i + 4, c] = 100 * (a.mean(1) - m.mean(1)) / m.mean(1)
            if K == 128:
                d = D.boot(f'{fam}128', f) - D.boot('mse12', f)
                g, ci = a.mean() - m.mean(), np.percentile(d, [2.5, 97.5])
            else:
                j = L(f'q5/q5_{fam}k{K}_vs_mse_f{f}.json')['difference']
                g, ci = j['diff'], j['ci95']
                assert abs(g - (a.mean() - m.mean())) < 3e-5
            foldv[fam][i, c] = [100 * g / m.mean(), 100 * ci[0] / m.mean(), 100 * ci[1] / m.mean()]


def cell_units(ds, path, ks):
    r = L(path)
    mse = r['pooled']['mse']['r_primary']
    out = {}
    for fam in ks:
        U = np.array([[100 * (c[f'{fam}{K}'] - c['mse']) / mse for K in ks[fam]] for c in CELLS[ds].values()])
        pooled = np.array([[100 * v / mse for v in (r['contrasts'][f'{fam}{K} - mse']['diff'], *r['contrasts'][f'{fam}{K} - mse']['ci'])] for K in ks[fam]])
        assert np.allclose(U.mean(0), pooled[:, 0], atol=2e-3), (ds, fam, U.mean(0), pooled[:, 0])
        out[fam] = (list(ks[fam]), U, pooled)
    return out


TH = cell_units('things', 'things/q7/q7_result_all.json', {'pw': (8, 16, 32, 64, 128, 256), 'snr': (8, 16, 32, 64, 128)})
PE = cell_units('perturb', 'perturb/q8/q8_result_all.json', {'pw': (8, 16, 32, 64, 128), 'snr': (8, 16, 32, 64)})

W, H = 6.75, 3.98
fig = plt.figure(figsize=(W, H))
card(fig, 0.0, 0.688, 1.0, 1.0)
card(fig, 0.0, 0.322, 1.0, 0.676)
card(fig, 0.0, 0.0, 0.672, 0.310)
card(fig, 0.684, 0.0, 1.0, 0.310)

# ================================================================================================ A fan charts
tag(fig, 0.008, 0.990, 'A', 'Gain over MSE against the number of directions $K$')
gs = fig.add_gridspec(1, 3, left=0.070, right=0.985, top=0.910, bottom=0.755, wspace=0.26)
mk = ('o', 's', '^', 'D')
ax = fig.add_subplot(gs[0])
ax.axvspan(128 / 1.21, 128 * 1.21, color='#FFE7BF', lw=0, zorder=0)
ax.text(128, 5.45, 'pre-specified $K$', ha='center', va='top', fontsize=5.2, color='#9A6A12')
for fam, col, m, lab in FAM:
    fan(ax, KS, unit[fam], col, mean=foldv[fam][:, :, 0].mean(0), marker=m)
    off = 0.885 if fam == 'pw' else 1.13
    for i in range(4):
        for c, K in enumerate(KS):
            v, lo, hi = foldv[fam][i, c]
            sig = lo > 0 or hi < 0
            ax.plot(K * off * (1 + 0.024 * (i - 1.5)), v, mk[i], ms=1.9, mfc=col if sig else 'white', mec=col, mew=0.45, zorder=6)
ax.set_ylim(-0.9, 5.6)
ax.set_title('Movie fMRI  (4 subjects $\\times$ 4 held-out folds)', fontsize=6.4, pad=3)
ax.set_ylabel('gain over MSE\n(% of its score)', linespacing=1.0)
ax.set_xlim(25, 660)
for ax_i, (data, title, ylim) in enumerate(((TH, 'Image fMRI, THINGS  (40 cells)', (-9, 37)), (PE, 'Perturb-seq  (40 cells)', (-17, 9))), start=1):
    ax = fig.add_subplot(gs[ax_i])
    for fam, col, m, lab in FAM:
        Ks, U, pooled = data[fam]
        fan(ax, Ks, U, col, mean=pooled[:, 0], ci=(pooled[:, 1], pooled[:, 2]), marker=m)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=6.4, pad=3)
    ax.set_xlim(6.5, 320 if ax_i == 1 else 160)
for ax in fig.axes:
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.set_xscale('log', base=2)
    ax.set_xticks([k for k in (8, 16, 32, 64, 128, 256, 512) if ax.get_xlim()[0] < k < ax.get_xlim()[1]])
    ax.set_xticklabels([str(int(k)) for k in ax.get_xticks()])
    ax.minorticks_off()
    ax.set_xlabel('number of directions $K$')
    ax.set_facecolor('none')
    clean(ax, grid='y')
h = [Line2D([], [], color=C_PW, lw=1.5, marker='o', ms=3.2, mec='white', mew=0.6, label='PW-$K$ (PCA-whitened)'), Line2D([], [], color=C_SNR, lw=1.5, marker='s', ms=3.2, mec='white', mew=0.6, label='SNR-$K$'),
     matplotlib.patches.Patch(fc=matplotlib.colors.to_rgba(MUTED, 0.45), ec='none', label='middle 50% of units'), matplotlib.patches.Patch(fc=matplotlib.colors.to_rgba(MUTED, 0.18), ec='none', label='middle 80%')]
fig.legend(handles=h, loc='upper right', bbox_to_anchor=(0.992, 0.998), ncol=4, frameon=False, fontsize=5.6, handlelength=1.5, columnspacing=1.0, handletextpad=0.4)

# ================================================================================================ B cortical maps
tag(fig, 0.008, 0.666, 'B', 'Movie fMRI: where SNR-$K$ gains over MSE')
fig.text(0.992, 0.6615, r'$\Delta r$ per parcel, mean of 4 subjects and 4 held-out folds; lines: borders of the seven networks', fontsize=5.4, ha='right', va='top', color=MUTED)
LIM = 0.04
atlas = matplotlib.colors.ListedColormap(NET_COL)
for i, nm in enumerate(NET_SHORT):
    fig.patches.append(matplotlib.patches.FancyBboxPatch((0.016, 0.598 - 0.0205 * i), 0.011, 0.0108, boxstyle='round,pad=0,rounding_size=0.002', transform=fig.transFigure, fc=NET_COL[i], ec='none'))
    fig.text(0.032, 0.6035 - 0.0205 * i, nm, fontsize=5.0, va='center', color=INK)
axk = fig.add_axes([0.012, 0.352, 0.096, 0.098])
place(axk, H3.render(net.astype(float), 'lh', 'lateral', atlas, -0.5, 6.5, width=500, shade=0.10))
fig.text(0.060, 0.3340, 'network key', fontsize=5.0, ha='center', color=MUTED)
fig.text(0.270, 0.6135, f'$K$ = 128 (pre-specified):  mean $\\Delta r$ = {1000 * G["snr", 128].mean():+.1f} $\\times10^{{-3}}$', fontsize=5.9, ha='center', va='center', fontweight='bold')
big = G['snr', 128].mean(0)
for r_, view in enumerate(('lateral', 'medial')):
    for c_, hemi in enumerate(('lh', 'rh')):
        a = fig.add_axes([0.118 + 0.152 * c_, 0.474 - 0.127 * r_, 0.150, 0.123])
        place(a, H3.render(big, hemi, view, DIV, -LIM, LIM, width=800))
fig.text(0.194, 0.3340, 'left hemisphere', fontsize=5.2, ha='center', color=MUTED)
fig.text(0.346, 0.3340, 'right hemisphere', fontsize=5.2, ha='center', color=MUTED)
cbar(fig, [0.436, 0.385, 0.009, 0.175], DIV, -LIM, LIM, r'$\Delta r$', ticks=[-LIM, 0, LIM], extend='both')
for i, K in enumerate((32, 64, 256, 512)):
    r_, c_ = divmod(i, 2)
    x0, y0 = 0.482 + 0.258 * c_, 0.470 - 0.137 * r_
    for v_, view in enumerate(('lateral', 'medial')):
        a = fig.add_axes([x0 + 0.126 * v_, y0, 0.124, 0.108])
        place(a, H3.render(G['snr', K].mean(0), 'lh', view, DIV, -LIM, LIM, width=600, line=0.45))
    fig.text(x0 + 0.125, y0 + 0.1145, f'$K$ = {K}   ({1000 * G["snr", K].mean():+.1f})', fontsize=5.7, ha='center', va='center')

# ================================================================================================ C dot matrix
tag(fig, 0.008, 0.302, 'C', 'By functional network: gain and share of parcels improved')
axc = fig.add_axes([0.105, 0.052, 0.425, 0.185])
vlim = 0.02
norm = matplotlib.colors.Normalize(-vlim, vlim)
size = lambda share: (3.0 + 5.4 * np.clip((np.asarray(share) - 0.3) / 0.7, 0, 1)) ** 2
xs, ys, cs, ss, weak = [], [], [], [], []
xt, xl = [], []
for b, (fam, col, m, lab) in enumerate(FAM):
    for c, K in enumerate(KS):
        x = c + b * (len(KS) + 0.8)
        xt.append(x)
        xl.append(str(K))
        g = G[fam, K]
        for n in range(7):
            v = g[:, net == n]
            xs.append(x); ys.append(n); cs.append(v.mean()); ss.append((v > 0).mean()); weak.append((v > 0).mean() < 0.5)
    axc.text(b * (len(KS) + 0.8) + 2, -0.92, lab + ' minus MSE', ha='center', va='bottom', fontsize=6.0, color=col, fontweight='bold')
xs, ys, cs, ss, weak = map(np.array, (xs, ys, cs, ss, weak))
axc.scatter(xs[~weak], ys[~weak], s=size(ss[~weak]), c=cs[~weak], cmap=DIV, norm=norm, edgecolors=INK, linewidths=0.35, zorder=3)
axc.scatter(xs[weak], ys[weak], s=size(ss[weak]), c=cs[weak], cmap=DIV, norm=norm, edgecolors=C_MSE, linewidths=0.5, linestyles=(0, (1.2, 0.8)), zorder=3)
axc.set_xlim(-0.6, 2 * len(KS) + 0.4)
axc.set_ylim(6.6, -0.6)
axc.set_xticks(xt)
axc.set_xticklabels(xl, fontsize=5.3)
axc.set_yticks(range(7))
axc.set_yticklabels(NET_SHORT, fontsize=5.6)
for lab_, c_ in zip(axc.get_yticklabels(), NET_COL):
    lab_.set_color(c_ if c_ != '#B8B27A' else '#7d7745')
    lab_.set_fontweight('bold')
axc.tick_params(length=0, pad=2)
axc.set_xlabel('number of directions $K$', labelpad=1.2)
for s_ in axc.spines.values():
    s_.set_visible(False)
axc.set_facecolor('none')
for n in range(7):
    axc.axhline(n, color=GRIDC, lw=0.4, zorder=0)
cb = cbar(fig, [0.560, 0.178, 0.090, 0.012], DIV, -vlim, vlim, '', ticks=[-vlim, 0, vlim], orientation='horizontal', extend='both')
fig.text(0.605, 0.208, r'colour: mean $\Delta r$', fontsize=5.4, ha='center', va='bottom')
axl = fig.add_axes([0.548, 0.050, 0.115, 0.060])
axl.scatter([0, 1, 2], [0, 0, 0], s=size([0.5, 0.75, 1.0]), c='#D5D9E0', edgecolors=INK, linewidths=0.35)
axl.set_xlim(-0.6, 2.6)
axl.set_ylim(-1, 1)
axl.set_axis_off()
for i, t in enumerate(('50%', '75%', '100%')):
    fig.text(0.548 + 0.115 * (i + 0.6) / 3.2, 0.046, t, fontsize=5.1, ha='center', va='top')
fig.text(0.605, 0.118, 'size: parcels improved', fontsize=5.4, ha='center', va='bottom')

# ================================================================================================ D radar by subject
tag(fig, 0.692, 0.302, 'D', 'By subject  (SNR-128 minus MSE)')
axr = fig.add_axes([0.782, 0.034, 0.185, 0.185 * W / H * 0.61], polar=True)
ang = np.linspace(0, 2 * np.pi, 7, endpoint=False)
close = lambda v: np.concatenate([v, v[:1]])
scol = ['#12355B', '#2C6FBB', '#7FB2E5', '#F2A65A']
g = G['snr', 128]
axr.set_theta_offset(np.pi / 2)
axr.set_theta_direction(-1)
hs = []
for j, s in enumerate(('S1', 'S2', 'S3', 'S5')):
    v = 1000 * np.array([g[j, net == n].mean() for n in range(7)])
    hs += axr.plot(close(ang), close(v), color=scol[j], lw=1.0, marker='o', ms=1.8, label=s, zorder=3 + j)
    axr.fill(close(ang), close(v), color=scol[j], alpha=0.10, zorder=2)
axr.set_ylim(0, 24)
axr.set_yticks([8, 16, 24])
axr.set_yticklabels([])
axr.set_rlabel_position(232)
axr.set_xticks(ang)
axr.set_xticklabels(['Visual', 'Somato-\nmotor', 'Dorsal\nattn.', 'Ventral\nattn.', 'Limbic', 'Control', 'Default'], fontsize=5.0, linespacing=0.9)
axr.tick_params(axis='x', pad=-3.2)
for lab_, c_ in zip(axr.get_xticklabels(), NET_COL):
    lab_.set_color(c_ if c_ != '#B8B27A' else '#7d7745')
    lab_.set_fontweight('bold')
axr.grid(lw=0.4, color='#C9CED6')
axr.spines['polar'].set_linewidth(0.5)
axr.set_facecolor('white')
fig.legend(handles=hs, loc='lower left', bbox_to_anchor=(0.690, 0.030), frameon=False, fontsize=5.4, handlelength=1.3, labelspacing=0.3, borderaxespad=0)
fig.text(0.694, 0.200, '$\\Delta r\\times10^{3}$\nrings: 8, 16, 24', fontsize=5.0, ha='left', va='top', color=MUTED, linespacing=1.25)
save(fig, 'fig2_ksweep')
print('mean gain % by K', {fam: np.round(foldv[fam][:, :, 0].mean(0), 2).tolist() for fam, *_ in FAM})
print('network gains at K=128 per subject (x1e3)', np.round([[1000 * g[j, net == n].mean() for n in range(7)] for j in range(4)], 1).tolist())
print('dots with fewer than half of the parcels improved:', int(weak.sum()), 'smallest share', float(ss.min()))
