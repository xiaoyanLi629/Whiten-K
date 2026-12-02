# -*- coding: utf-8 -*-
"""figstyle.py: shared look of the redrawn Figures 1-3 (sans-serif type, one palette, panel cards, fan charts, tile and dot matrices, cortical flat maps).
Imports the data and surface helpers of common.py and overrides its rcParams."""
import matplotlib
import nibabel as nib
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch

from common import (ANNOT, DATA, FS, GAIN_CMAP, HERE, NET_COL, NET_SHORT, NETS, OUT, POS, Data, Surface, plt, show)  # noqa: F401

from matplotlib import font_manager as _fm


def _arial_italics():
    """Machines without Arial italic (the Linux server): answer the requests for Arial italic and bold italic with Arimo, the open font with the same metrics."""
    have = {(f.name, f.style, int(f.weight)) for f in _fm.fontManager.ttflist}
    for weight in (400, 700):
        if ('Arial', 'italic', weight) in have:
            continue
        for f in _fm.fontManager.ttflist:
            if f.name == 'Arimo' and f.style == 'italic' and int(f.weight) == weight:
                _fm.fontManager.ttflist.append(_fm.FontEntry(fname=f.fname, name='Arial', style='italic', variant='normal', weight=weight, stretch='normal', size='scalable'))
                break


_arial_italics()

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'custom', 'mathtext.rm': 'Arial',
                     'mathtext.it': 'Arial:italic', 'mathtext.bf': 'Arial:bold', 'mathtext.sf': 'Arial', 'font.size': 6.6, 'axes.titlesize': 7.0, 'axes.labelsize': 6.6,
                     'xtick.labelsize': 5.9, 'ytick.labelsize': 5.9, 'legend.fontsize': 5.9, 'axes.linewidth': 0.55, 'xtick.major.width': 0.55, 'ytick.major.width': 0.55,
                     'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.labelpad': 1.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.dpi': 450, 'axes.edgecolor': '#2B2F36', 'xtick.color': '#2B2F36', 'ytick.color': '#2B2F36', 'text.color': '#1F2328', 'axes.labelcolor': '#1F2328',
                     'hatch.linewidth': 0.5})

INK, MUTED, GRIDC, CARD = '#1F2328', '#6B7280', '#E3E6EB', '#F5F6F8'
C_MSE, C_PW, C_SNR, C_ALT, C_SHUF, C_NEG = '#5F6B7A', '#2C6FBB', '#E4572E', '#8E6BBF', '#1B9E77', '#B2182B'
SEQ3 = ['#A9C4E4', '#5B93CF', '#1F4E8C']                                          # n/4, n/2, n
KSEQ = LinearSegmentedColormap.from_list('kseq', ['#FEE3C8', '#FDAE6B', '#E4572E', '#8C2D04'])
ACC2 = LinearSegmentedColormap.from_list('acc2', ['#0B0724', '#3B0F70', '#8C2981', '#DE4968', '#FE9F6D', '#FCFDBF'])
DIV = LinearSegmentedColormap.from_list('div', ['#0B2F66', '#2166AC', '#67A9CF', '#D1E5F0', '#F7F7F5', '#FDDBC7', '#EF8A62', '#C5372C', '#7A0B1C'])


def lighten(c, f):
    r = np.array(to_rgb(c))
    return tuple(r + (1 - r) * f)


def clean(ax, grid=None):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRIDC, lw=0.5, zorder=0)
        ax.set_axisbelow(True)


def card(fig, x0, y0, x1, y1, color=CARD, z=-5):
    """Rounded background behind a group of axes; figure-fraction coordinates."""
    w, h = fig.get_size_inches()
    r = 0.045
    p = FancyBboxPatch((x0 * w + r, y0 * h + r), (x1 - x0) * w - 2 * r, (y1 - y0) * h - 2 * r, boxstyle=f'round,pad={r},rounding_size=0.07', transform=fig.dpi_scale_trans,
                       facecolor=color, edgecolor='none', zorder=z)
    fig.add_artist(p)
    return p


def tag(fig, x, y, letter, title=None, size=9.2):
    fig.text(x, y, letter, fontsize=size, fontweight='bold', va='top', ha='left', color=INK)
    if title:
        w = fig.get_size_inches()[0]
        fig.text(x + 0.165 / w, y - 0.0035, title, fontsize=7.1, fontweight='bold', va='top', ha='left', color=INK)


def fan(ax, x, units, color, mean=None, ci=None, marker='o', label=None, z=3, bands=((10, 90), (25, 75)), ms=3.4, lw=1.5):
    """units: (n_units, len(x)).  Shaded percentile bands across units, mean line with white-edged markers, optional interval bars for the mean."""
    units = np.asarray(units, float)
    for (lo, hi), a in zip(bands, (0.16, 0.30)):
        ax.fill_between(x, np.percentile(units, lo, 0), np.percentile(units, hi, 0), color=color, alpha=a, lw=0, zorder=z - 1)
    m = units.mean(0) if mean is None else np.asarray(mean)
    if ci is not None:
        ax.vlines(x, ci[0], ci[1], color=color, lw=1.0, zorder=z + 1)
    ax.plot(x, m, color='white', lw=lw + 1.3, zorder=z, solid_capstyle='round')
    ax.plot(x, m, color=color, lw=lw, zorder=z + 1, solid_capstyle='round', label=label)
    ax.plot(x, m, marker, ms=ms, mfc=color, mec='white', mew=0.7, ls='none', zorder=z + 2)
    return m


def tiles(ax, T, cmap, lim, fmt='{:+.1f}', scale=1.0, fs=5.3, gap=0.07, mark=None, round_=0.10, textcolor=None):
    """Heat map drawn as rounded tiles with white gaps.  mark: boolean array, outlined cells."""
    n, m = T.shape
    norm = matplotlib.colors.Normalize(-lim, lim) if np.isscalar(lim) else matplotlib.colors.Normalize(*lim)
    for i in range(n):
        for j in range(m):
            if not np.isfinite(T[i, j]):
                continue
            c = cmap(norm(T[i, j]))
            ax.add_patch(FancyBboxPatch((j - 0.5 + gap, i - 0.5 + gap), 1 - 2 * gap, 1 - 2 * gap, boxstyle=f'round,pad=0,rounding_size={round_}', fc=c, ec='none', zorder=2))
            if mark is not None and mark[i, j]:
                ax.add_patch(FancyBboxPatch((j - 0.5 + gap, i - 0.5 + gap), 1 - 2 * gap, 1 - 2 * gap, boxstyle=f'round,pad=0,rounding_size={round_}', fc='none', ec=INK, lw=0.9, zorder=3))
            if fmt:
                lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                ax.text(j, i, fmt.format(scale * T[i, j]), ha='center', va='center', fontsize=fs, color=(textcolor or ('white' if lum < 0.52 else INK)), zorder=4)
    ax.set_xlim(-0.5, m - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return norm


def cbar(fig, rect, cmap, vmin, vmax, label='', ticks=None, orientation='vertical', extend='neither', fmt='%g', fs=5.6):
    cax = fig.add_axes(rect)
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin, vmax), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation=orientation, ticks=ticks, format=fmt, extend=extend, extendfrac=0.06)
    cb.outline.set_visible(False)
    cb.ax.tick_params(width=0.4, length=1.6, labelsize=fs, pad=1.2)
    if label:
        if orientation == 'vertical':
            cax.set_title(label, fontsize=fs + 0.4, pad=3)
        else:
            cb.set_label(label, fontsize=fs + 0.4, labelpad=1.5)
    return cb


# ------------------------------------------------------------------------------------------------------------------------------- flat maps
class Flat:
    """Both hemispheres of fsaverage6 flattened (FreeSurfer flat patches from nilearn), Schaefer parcels, optional borders of the seven networks."""

    def __init__(self):
        rows = [l.split('\t') for l in open(DATA / 'Schaefer2018_1000Parcels_7Networks_order.txt') if l.strip()]
        tab = {r[1].strip(): i for i, r in enumerate(rows)}
        self.net = np.array([NETS.index(r[1].split('_')[2]) for r in rows])
        self.h = {}
        for hemi, side in (('lh', 'left'), ('rh', 'right')):
            g = nib.load(FS / f'flat_{side}.gii.gz')
            xy, tri = np.asarray(g.darrays[0].data, float)[:, :2], np.asarray(g.darrays[1].data, int)
            sulc = np.asarray(nib.load(FS / f'sulc_{side}.gii.gz').darrays[0].data, float)
            lab, _, nm = nib.freesurfer.read_annot(ANNOT / f'{hemi}.Schaefer2018_1000Parcels_7Networks_order.annot')
            idx = np.full(len(lab), -1)
            for i, n in enumerate(nm):
                if n.decode() in tab:
                    idx[lab == i] = tab[n.decode()]
            fv = idx[tri]
            tri = tri[(fv >= 0).all(1)]
            fpar = idx[tri[:, 0]]
            used = np.unique(tri)
            xy = xy - xy[used].mean(0)
            s = sulc[tri].mean(1)
            s = np.clip((s - np.percentile(s, 2)) / (np.percentile(s, 98) - np.percentile(s, 2)), 0, 1)
            e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
            f_of = np.tile(np.arange(len(tri)), 3)
            order = np.lexsort((e[:, 1], e[:, 0]))
            e, f_of = e[order], f_of[order]
            same = (e[1:] == e[:-1]).all(1)
            pair = np.where(same)[0]
            single = np.ones(len(e), bool)
            single[pair] = False
            single[pair + 1] = False
            fn = self.net[fpar]
            diff = fn[f_of[pair]] != fn[f_of[pair + 1]]
            self.h[hemi] = dict(xy=xy, tri=tri, fpar=fpar, sulc=s, border=e[pair[diff]], rim=e[single], ext=(xy[used].min(0), xy[used].max(0)))

    def draw(self, ax, values, cmap, vmin, vmax, borders=True, gap=18.0, shade=0.20, lw=0.45, rim_lw=0.5, border_color='#1b1b1b', labels=False):
        norm = matplotlib.colors.Normalize(vmin, vmax)
        x_off = {'lh': -(self.h['lh']['ext'][1][0] + gap / 2), 'rh': -(self.h['rh']['ext'][0][0]) + gap / 2}
        lo, hi = [], []
        for hemi in ('lh', 'rh'):
            d = self.h[hemi]
            xy = d['xy'] + np.array([x_off[hemi], 0.0])
            rgb = np.asarray(cmap(norm(np.asarray(values, float)[d['fpar']])))[:, :3] * (1 - shade * d['sulc'][:, None])
            ax.add_collection(PolyCollection(xy[d['tri']], facecolors=rgb, edgecolors=rgb, linewidths=0.15, rasterized=True, zorder=1))
            if borders:
                ax.add_collection(LineCollection(xy[d['border']], colors=border_color, linewidths=lw, alpha=0.75, capstyle='round', zorder=2, rasterized=True))
            ax.add_collection(LineCollection(xy[d['rim']], colors='#2B2F36', linewidths=rim_lw, capstyle='round', zorder=3, rasterized=True))
            used = np.unique(d['tri'])
            lo.append(xy[used].min(0))
            hi.append(xy[used].max(0))
            if labels:
                ax.text(xy[used][:, 0].mean(), xy[used][:, 1].min() - 6, 'left hemisphere' if hemi == 'lh' else 'right hemisphere', ha='center', va='top', fontsize=5.6, color=MUTED)
        lo, hi = np.min(lo, 0), np.max(hi, 0)
        ax.set_xlim(lo[0] - 3, hi[0] + 3)
        ax.set_ylim(lo[1] - (14 if labels else 3), hi[1] + 3)
        ax.set_aspect('equal')
        ax.set_axis_off()
        return x_off


def save(fig, name, pad=0.01):
    """Write to a local temporary folder first and copy into out/ with retries (the project folder is on a synced volume where a direct write can time out)."""
    import shutil
    import tempfile
    import time
    tmp = tempfile.mkdtemp()
    for ext in ('pdf', 'png'):
        fig.savefig(f'{tmp}/{name}.{ext}', bbox_inches='tight', pad_inches=pad, dpi=450 if ext == 'pdf' else 300)
        for attempt in range(5):
            try:
                shutil.copyfile(f'{tmp}/{name}.{ext}', OUT / f'{name}.{ext}')
                break
            except OSError as e:
                print('copy failed, retrying:', e)
                time.sleep(2)
        else:
            raise RuntimeError(f'could not write {name}.{ext}')
    shutil.rmtree(tmp, ignore_errors=True)
    plt.close(fig)
    print('saved', name)
