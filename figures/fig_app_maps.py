# -*- coding: utf-8 -*-
"""fig_app_maps.py: appendix figure with cortical maps of the movie data (inflated surface).  A: share of each parcel's training variance carried by the four leading
principal-component rank bands (fold 5, mean of four subjects; data/figdata2.npz).  B: SNR-128 minus MSE (12 epochs) per parcel for every subject, mean of the four held-out folds
(data/figdata.npz)."""
import numpy as np

from figstyle import ACC2, DIV, HERE, MUTED, Data, card, cbar, plt, save, tag
from surf_hd import HD, place

D, H3 = Data(), HD()
Z2 = np.load(HERE / 'data/figdata2.npz', allow_pickle=False)
share = Z2['band_share'].mean(0)
g = (D.r('snr128') - D.r('mse12')).mean(0)                                       # (S, P)
bins = ['1–5', '6–20', '21–64', '65–128']
W, H = 6.75, 3.30
fig = plt.figure(figsize=(W, H))
card(fig, 0.0, 0.512, 1.0, 1.0)
card(fig, 0.0, 0.0, 1.0, 0.494)


def block(values, y_top, cmap, vmin, vmax, titles, **kw):
    """Four items side by side; each item: lateral (top) and medial (bottom) views of the left and right hemisphere."""
    for j, (v, title) in enumerate(zip(values, titles)):
        x0 = 0.010 + 0.2345 * j
        fig.text(x0 + 0.115, y_top, title, fontsize=5.9, ha='center', va='center')
        for r_, view in enumerate(('lateral', 'medial')):
            for c_, hemi in enumerate(('lh', 'rh')):
                a = fig.add_axes([x0 + 0.115 * c_, y_top - 0.185 - 0.168 * r_, 0.113, 0.165])
                place(a, H3.render(v, hemi, view, cmap, vmin, vmax, width=600, **kw))


tag(fig, 0.008, 0.986, 'A', "Share of each parcel's variance carried by a rank band")
fig.text(0.992, 0.979, 'training runs of fold 5, mean of four subjects; left and right hemisphere, lateral (top) and medial (bottom)', fontsize=5.4, ha='right', va='top', color=MUTED)
block(share[:4], 0.905, ACC2, 0, 0.6, [f'ranks {bins[b]}   (mean {100 * share[b].mean():.0f}%)' for b in range(4)], line=0.35, shade=0.16)
cbar(fig, [0.958, 0.620, 0.008, 0.230], ACC2, 0, 0.6, 'share', ticks=[0, 0.3, 0.6], extend='max')
tag(fig, 0.008, 0.480, 'B', 'SNR-128 minus MSE for every subject')
fig.text(0.992, 0.473, r'$\Delta r$ per parcel, mean of the four held-out folds; titles: mean ($\times10^{-3}$) and share of parcels with a gain', fontsize=5.4, ha='right', va='top', color=MUTED)
block(g, 0.399, DIV, -0.04, 0.04, [f'{s}   (mean {1000 * g[j].mean():+.1f}; {100 * (g[j] > 0).mean():.1f}% gain)' for j, s in enumerate(('S1', 'S2', 'S3', 'S5'))])
cbar(fig, [0.958, 0.105, 0.008, 0.230], DIV, -0.04, 0.04, r'$\Delta r$', ticks=[-0.04, 0, 0.04], extend='both')
save(fig, 'fig_app_maps')
print('band shares', np.round(share.mean(1)[:4], 3).tolist(), '| gain per subject', np.round(g.mean(1), 4).tolist(), '| share of parcels gaining', np.round((g > 0).mean(1), 3).tolist())
