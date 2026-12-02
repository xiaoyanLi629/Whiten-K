# -*- coding: utf-8 -*-
"""common.py: data loading and shared helpers for the paper figures.  Numbers come only from data/figdata.npz and the result files."""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pyvista as pv
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
POS = HERE.parent / 'results'                                     # the result files shipped with the release
DATA = HERE / 'data'
OUT = HERE / 'out'
FS = HERE / 'external/nilearn_data/fsaverage6'
ANNOT = HERE / 'external/schaefer_fs6'
OUT.mkdir(exist_ok=True)

FOLDS = (5, 7, 2, 8)
FOLD_LABEL = {5: 'Friends S6', 7: 'Life + Figures', 2: 'Friends S3', 8: 'Bourne + Wolf'}
SUBJECTS = ('S1', 'S2', 'S3', 'S5')
NETS = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
NET_SHORT = ['Visual', 'Somatomotor', 'Dorsal attn.', 'Ventral attn.', 'Limbic', 'Control', 'Default']
NET_COL = ['#781286', '#4682B4', '#00760E', '#C43AFA', '#B8B27A', '#E69422', '#CD3E4E']     # Yeo-7 colours (limbic darkened for print)
LABEL = {'ridge': 'Linear ridge', 'banded': 'Banded ridge', 'corr': 'Correlation', 'corrmse': 'Corr. + MSE', 'msecorr': 'MSE + corr.', 'mse3e4': 'MSE (tuned lr)',
         'mse12': 'MSE (12 ep.)', 'mse9': 'MSE (9 ep.)', 'recal': 'Recalibrated MSE', 'pw128': 'PW-128 (ours)', 'snr128': 'SNR-128 (ours)'}
COL = {'ridge': '#9E9E9E', 'banded': '#616161', 'corr': '#8C6BB1', 'corrmse': '#9E9AC8', 'msecorr': '#BCBDDC', 'mse3e4': '#6BAED6', 'mse12': '#9ECAE1', 'mse9': '#2171B5',
       'recal': '#41AB5D', 'pw128': '#FD8D3C', 'snr128': '#D7301F'}

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman'], 'mathtext.fontset': 'stix', 'font.size': 7.5,
                     'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 6.8, 'ytick.labelsize': 6.8, 'legend.fontsize': 6.8, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'savefig.dpi': 400, 'figure.dpi': 150})

# diverging map with a neutral light centre, for gains
GAIN_CMAP = LinearSegmentedColormap.from_list('gain', ['#053061', '#2166ac', '#4393c3', '#a6d3e8', '#f2f2f0', '#fdc29b', '#e8704d', '#b2182b', '#67001f'])
ACC_CMAP = LinearSegmentedColormap.from_list('acc', ['#1b1034', '#3b0f70', '#8c2981', '#de4968', '#fe9f6d', '#fcfdbf'])


def panel(ax, letter, dx=-0.02, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='right')


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print('saved', name)


class Data:
    def __init__(self):
        z = np.load(DATA / 'figdata.npz', allow_pickle=False)
        self.z = z
        self.net = z['net']
        self.models = {f: [str(m) for m in z[f'models_f{f}']] for f in FOLDS}
        self.common = [m for m in self.models[5] if all(m in self.models[f] for f in FOLDS)]

    def r(self, model):
        """(folds, subjects, parcels) correlation."""
        return np.stack([self.z[f'r_f{f}'][self.models[f].index(model)] for f in FOLDS])

    def boot(self, model, f):
        return self.z[f'boot_f{f}'][self.models[f].index(model)]


# ------------------------------------------------------------------------------------------------------------------------------- surfaces
def _parcel_table():
    rows = [l.split('\t') for l in open(DATA / 'Schaefer2018_1000Parcels_7Networks_order.txt') if l.strip()]
    assert len(rows) == 1000
    return {r[1].strip(): i for i, r in enumerate(rows)}


class Surface:
    def __init__(self, kind='infl'):
        names = _parcel_table()
        self.h = {}
        used = []
        for hemi, side in (('lh', 'left'), ('rh', 'right')):
            g = nib.load(FS / f'{kind}_{side}.gii.gz')
            xyz, tri = np.asarray(g.darrays[0].data, float), np.asarray(g.darrays[1].data, int)
            sulc = np.asarray(nib.load(FS / f'sulc_{side}.gii.gz').darrays[0].data, float)
            lab, _, nm = nib.freesurfer.read_annot(ANNOT / f'{hemi}.Schaefer2018_1000Parcels_7Networks_order.annot')
            assert len(lab) == len(xyz)
            idx = np.full(len(lab), -1)
            for i, n in enumerate(nm):
                n = n.decode()
                if n in names:
                    idx[lab == i] = names[n]
                    used.append(names[n])
            self.h[hemi] = dict(xyz=xyz - xyz.mean(0), tri=tri, sulc=sulc, idx=idx)
        assert sorted(used) == list(range(1000)), f'atlas names do not match the parcel table ({len(set(used))} matched)'
        ext = np.max([np.ptp(self.h[h]['xyz'], 0) for h in self.h], 0)
        self.half_w, self.half_h = ext[1] / 2, ext[2] / 2

    def _colors(self, hemi, values, cmap, vmin, vmax, net, outline):
        d = self.h[hemi]
        s = np.clip((d['sulc'] - np.percentile(d['sulc'], 2)) / (np.percentile(d['sulc'], 98) - np.percentile(d['sulc'], 2)), 0, 1)    # 0 gyrus .. 1 sulcus
        base = (0.80 - 0.30 * (s > np.median(s)) * 1.0 * 0.6 - 0.12 * s)[:, None] * np.ones(3)
        rgb = base.copy()
        ok = d['idx'] >= 0
        v = np.full(len(ok), np.nan)
        v[ok] = values[d['idx'][ok]]
        show = np.isfinite(v)
        c = cmap(np.clip((v[show] - vmin) / (vmax - vmin), 0, 1))[:, :3]
        rgb[show] = c * (1.0 - 0.20 * s[show][:, None])
        if outline and net is not None:
            nv = np.full(len(ok), -1)
            nv[ok] = net[d['idx'][ok]]
            t = d['tri']
            edge = np.zeros(len(ok), bool)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                diff = (nv[t[:, a]] != nv[t[:, b]]) & (nv[t[:, a]] >= 0) & (nv[t[:, b]] >= 0)
                edge[t[diff, a]] = True
            rgb[edge] = rgb[edge] * 0.58
        return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    def render(self, values, hemi, view, cmap, vmin, vmax, net=None, outline=False, size=(1100, 800)):
        """RGBA image (transparent background), cropped.  view: 'lateral' | 'medial' | 'dorsal'."""
        d = self.h[hemi]
        faces = np.hstack([np.full((len(d['tri']), 1), 3), d['tri']]).astype(np.int64)
        mesh = pv.PolyData(d['xyz'], faces)
        mesh['rgb'] = self._colors(hemi, values, cmap, vmin, vmax, net, outline)
        p = pv.Plotter(off_screen=True, window_size=size, lighting='none')
        p.add_mesh(mesh, scalars='rgb', rgb=True, smooth_shading=True, ambient=0.34, diffuse=0.70, specular=0.06, specular_power=12)
        side = {('lh', 'lateral'): -1, ('lh', 'medial'): 1, ('rh', 'lateral'): 1, ('rh', 'medial'): -1}.get((hemi, view), 0)
        if view == 'dorsal':
            pos, up = (0, 0, 600), (0, 1, 0)
        else:
            pos, up = (600 * side, 0, 0), (0, 0, 1)
        p.camera_position = [pos, (0, 0, 0), up]
        p.enable_parallel_projection()
        p.camera.parallel_scale = max(self.half_h, self.half_w * size[1] / size[0]) * 1.06
        for off, k in (((-0.35, 0.45), 0.62), ((0.55, 0.15), 0.30), ((0.0, -0.6), 0.16)):
            light = pv.Light(light_type='camera light', intensity=k)
            light.position = (off[0], off[1], 1.0)
            p.add_light(light)
        p.enable_anti_aliasing('ssaa')
        img = p.screenshot(return_img=True, transparent_background=True)
        p.close()
        a = img[..., 3] > 8
        ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
        return img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


VIEWS = (('lh', 'lateral'), ('lh', 'medial'), ('rh', 'medial'), ('rh', 'lateral'))


def show(ax, img):
    ax.imshow(img, interpolation='lanczos')
    ax.set_axis_off()


def colorbar(fig, cax, cmap, vmin, vmax, label, ticks=None, orientation='vertical', fmt=None, extend='neither'):
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(vmin, vmax), cmap=cmap)
    cb = fig.colorbar(sm, cax=cax, orientation=orientation, ticks=ticks, format=fmt, extend=extend, extendfrac=0.045)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(width=0.4, length=2, labelsize=6.3)
    cb.set_label(label, fontsize=6.8, labelpad=2)
    return cb
