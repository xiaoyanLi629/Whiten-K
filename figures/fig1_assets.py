# -*- coding: utf-8 -*-
"""fig1_assets.py: real-data thumbnails embedded in the architecture figure (Figure 1).  All from data/figdata*.npz (movie data, fold 5 unless stated)."""
import matplotlib
import numpy as np

from figstyle import (ACC2, C_MSE, C_PW, C_SNR, DIV, Data, HERE, INK, MUTED, NET_COL, clean, plt)
from surf_hd import HD

D, H3 = Data(), HD()
Z3 = np.load(HERE / 'data/figdata3.npz')
T = HERE / 'thumbs'
T.mkdir(exist_ok=True)
net = D.net
order = np.argsort(net, kind='stable')

# ---- covariance thumbnails (subject 1, training runs of fold 5), parcels ordered by network
for key, name in (('C_y', 'cov_y'), ('C_sig', 'cov_s'), ('C_res', 'cov_r')):
    C = Z3[key][np.ix_(order, order)].astype(float)
    off = C[~np.eye(1000, dtype=bool)]
    lim = np.percentile(np.abs(off), 99.0)
    img = C.reshape(250, 4, 250, 4).mean((1, 3))
    rgb = DIV(np.clip((img + lim) / (2 * lim), 0, 1))[:, :, :3]
    strip = np.array([matplotlib.colors.to_rgb(NET_COL[k]) for k in net[order].reshape(250, 4)[:, 0]])
    w = 9
    canvas = np.ones((250 + w + 3, 250 + w + 3, 3))
    canvas[w + 3:, w + 3:] = rgb
    canvas[w + 3:, :w] = strip[:, None, :]
    canvas[:w, w + 3:] = strip[None, :, :]
    plt.imsave(T / f'{name}.png', np.kron(canvas, np.ones((3, 3, 1))))
    print(name, 'trace', np.trace(Z3[key]), 'colour limit', lim)
print('share of the variance in the shared part', np.trace(Z3['C_sig']) / np.trace(Z3['C_y']))

# ---- spectra (drawn at the size at which they are included, 2.25 cm wide)
ev, mu = D.z['pca_ev'], D.z['snr_mu']
cols = ['#12355B', '#2C6FBB', '#7FB2E5', '#F2A65A']
for name, Y, ylab, col in (('spec_pca', ev[:, :512] / ev.sum(1, keepdims=True), r'$\lambda_k\,/\,\Sigma\lambda$', C_PW), ('spec_snr', np.maximum(mu, 1e-4), r'$\mu_k$', C_SNR)):
    fig, ax = plt.subplots(figsize=(0.80, 0.56))
    ax.axvspan(1, 128, color=matplotlib.colors.to_rgba(col, 0.13), lw=0, zorder=0)
    for j in range(4):
        ax.loglog(np.arange(1, 513), Y[j], color=cols[j], lw=0.7)
    ax.axvline(128, color=col, lw=0.55, ls=(0, (3, 2)))
    if name == 'spec_snr':
        ax.axhline(1, color=MUTED, lw=0.45, ls=':')
    ax.set_xlabel('direction $k$', fontsize=5.0, labelpad=0.2)
    ax.set_ylabel(ylab, fontsize=5.2, labelpad=0.2)
    ax.tick_params(labelsize=4.5, pad=0.6, length=1.3, width=0.4)
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(['1', '10', '100'])
    ax.minorticks_off()
    ax.text(0.05, 0.08, '$K$ = 128', transform=ax.transAxes, fontsize=4.6, ha='left', va='bottom', color=col)
    for sp in ax.spines.values():
        sp.set_linewidth(0.45)
    clean(ax)
    fig.savefig(T / f'{name}.pdf', bbox_inches='tight', pad_inches=0.01, transparent=True)
    plt.close(fig)

# ---- weight on each whitened principal direction: MSE (proportional to the variance) against equal weights, subject 1 (included 3.4 cm wide)
e1 = ev[0]
k = np.arange(1, 257)
fig, ax = plt.subplots(figsize=(1.24, 0.70))
ax.fill_between(k, 2e-4, e1[:256] / e1.sum(), step='mid', color=matplotlib.colors.to_rgba(C_MSE, 0.50), lw=0)
ax.step(k, e1[:256] / e1.sum(), where='mid', color=C_MSE, lw=0.6)
ax.fill_between(k[:128], 2e-4, 1 / 128, step='mid', color=matplotlib.colors.to_rgba(C_SNR, 0.22), lw=0)
ax.step(np.append(k[:128], 128.5), np.append(np.full(128, 1 / 128), 2e-4), where='mid', color=C_SNR, lw=1.0)
ax.set_yscale('log')
ax.set_ylim(2e-4, 0.4)
ax.set_xlim(1, 256)
ax.set_xticks([1, 64, 128, 192, 256])
ax.set_yticks([1e-3, 1e-2, 1e-1])
ax.tick_params(labelsize=4.5, pad=0.6, length=1.3, width=0.4)
ax.minorticks_off()
ax.set_xlabel('whitened direction $k$ (by variance)', fontsize=5.0, labelpad=0.2)
ax.set_ylabel('weight in the loss', fontsize=5.0, labelpad=0.2)
ax.text(9, 0.25, r'MSE: $\propto\lambda_k$', fontsize=5.0, color=C_MSE, va='top')
ax.text(134, 0.02, 'equal for $k\\leq K$,\nzero beyond', fontsize=5.0, color=C_SNR, va='center', linespacing=0.95)
for sp in ax.spines.values():
    sp.set_linewidth(0.45)
clean(ax)
fig.savefig(T / 'weights.pdf', bbox_inches='tight', pad_inches=0.01, transparent=True)
plt.close(fig)

# ---- patterns of the leading directions (subject 1, left hemisphere)
for key, name in (('snr_pattern', 'snr'), ('pca_comp', 'pca')):
    P = D.z[key].astype(float)[0]
    for i in range(3):
        v = P[:, i].copy()
        if v[net == 0].mean() < 0:
            v *= -1
        v /= np.percentile(np.abs(v), 99)
        plt.imsave(T / f'{name}{i + 1}.png', H3.render(v, 'lh', 'lateral', DIV, -1, 1, width=700, borders=False))

# ---- accuracy maps of every subject (SNR-128, mean over the four held-out folds)
acc = D.r('snr128').mean(0)
for j, s in enumerate(('S1', 'S2', 'S3', 'S5')):
    for view in ('lateral', 'medial'):
        plt.imsave(T / f'acc_{s}_{view}.png', H3.render(acc[j], 'lh', view, ACC2, 0, 0.7, width=700, borders=False, shade=0.16))
print('accuracy per subject', np.round(acc.mean(1), 4).tolist())

# ---- parcellation key (lateral and medial view coloured by network)
atlas = matplotlib.colors.ListedColormap(NET_COL)
pair = [H3.render(net.astype(float), 'lh', view, atlas, -0.5, 6.5, width=800, shade=0.10) for view in ('lateral', 'medial')]
hh = max(p.shape[0] for p in pair)
canvas = np.zeros((hh, sum(p.shape[1] for p in pair) + 30, 4), np.uint8)
x = 0
for p_ in pair:
    canvas[(hh - p_.shape[0]) // 2:(hh - p_.shape[0]) // 2 + p_.shape[0], x:x + p_.shape[1]] = p_
    x += p_.shape[1] + 30
plt.imsave(T / 'atlas_pair.png', canvas)

# ---- measured and predicted response of one parcel in a held-out episode (subject 1, fold 5; included 3.0 cm wide)
y, p = Z3['ts_y_0'], Z3['ts_snr_0']
sl = slice(40, 220)
a_, b_ = y[sl, 0], p[sl, 0]
a_, b_ = (a_ - a_.mean()) / a_.std(), (b_ - b_.mean()) / b_.std()
fig, ax = plt.subplots(figsize=(1.14, 0.40))
ax.plot(a_, color='#9AA1AC', lw=0.7)
ax.plot(b_, color=C_SNR, lw=0.8)
ax.set_yticks([])
ax.set_xticks([0, 60, 120, 180])
for sp in ('top', 'right', 'left'):
    ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_linewidth(0.45)
ax.tick_params(labelsize=4.5, pad=0.6, length=1.3, width=0.4)
ax.set_xlabel('time (TRs)', fontsize=4.8, labelpad=0.1)
fig.savefig(T / 'ts.pdf', bbox_inches='tight', pad_inches=0.01, transparent=True)
plt.close(fig)
print('time-series window: parcel', int(Z3['ts_parcels'][0]), 'r in the window', round(float(np.corrcoef(a_, b_)[0, 1]), 3), 'r over the fold', round(float(Z3['ts_r'][0]), 3))
print('assets written')
