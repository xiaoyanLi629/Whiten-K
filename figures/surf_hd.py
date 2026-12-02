# -*- coding: utf-8 -*-
"""surf_hd.py: smooth three-dimensional cortical renderings.  Inflated fsaverage surface at full resolution (163,842 vertices per hemisphere), Schaefer-1000 parcels; parcel and
network boundaries are smoothed on the mesh (a few rounds of neighbour averaging of the label memberships) and anti-aliased, and every image is rendered at twice the stored size."""
import nibabel as nib
import numpy as np
import pyvista as pv
from PIL import Image
from scipy import sparse

from common import DATA, HERE, NETS

FS7 = HERE / 'external/nilearn_data/fsaverage'
ANNOT7 = HERE / 'external/schaefer_fs7'
VIEWS4 = (('lh', 'lateral'), ('lh', 'medial'), ('rh', 'medial'), ('rh', 'lateral'))


class HD:
    def __init__(self, smooth_iters=7, sharpen=4.0):
        rows = [l.split('\t') for l in open(DATA / 'Schaefer2018_1000Parcels_7Networks_order.txt') if l.strip()]
        tab = {r[1].strip(): i for i, r in enumerate(rows)}
        self.net = np.array([NETS.index(r[1].split('_')[2]) for r in rows])
        self.h, used = {}, []
        for hemi, side in (('lh', 'left'), ('rh', 'right')):
            g = nib.load(FS7 / f'infl_{side}.gii.gz')
            xyz, tri = np.asarray(g.darrays[0].data, float), np.asarray(g.darrays[1].data, np.int64)
            n = len(xyz)
            sulc = np.asarray(nib.load(FS7 / f'sulc_{side}.gii.gz').darrays[0].data, float)
            lab, _, names = nib.freesurfer.read_annot(ANNOT7 / f'{hemi}.Schaefer2018_1000Parcels_7Networks_order.annot')
            assert len(lab) == n
            idx = np.full(n, 1000)                                                 # class 1000: medial wall
            for i, nm in enumerate(names):
                nm = nm.decode()
                if nm in tab:
                    idx[lab == i] = tab[nm]
                    used.append(tab[nm])
            e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
            A = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
            A = ((A + A.T) > 0).astype(np.float32) + sparse.identity(n, dtype=np.float32, format='csr')
            W = sparse.diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
            P = sparse.csr_matrix((np.ones(n, np.float32), (np.arange(n), idx)), shape=(n, 1001))
            for _ in range(smooth_iters):
                P = W @ P
                P.data[P.data < 2e-3] = 0.0
                P.eliminate_zeros()
            S = P.copy()
            S.data = S.data ** sharpen
            S = sparse.diags(1.0 / np.asarray(S.sum(1)).ravel()) @ S              # soft, anti-aliased membership
            to_net = np.zeros((1001, 8), np.float32)
            to_net[np.arange(1000), self.net] = 1
            to_net[1000, 7] = 1
            Q = np.asarray((P @ to_net))
            Q = Q / Q.sum(1, keepdims=True)
            border = np.clip((1.0 - Q.max(1)) * 2.1 - 0.30, 0, 1)                 # 0 inside a network, 1 on its boundary
            pm = np.asarray(P.max(axis=1).todense()).ravel() / np.asarray(P.sum(1)).ravel()
            pborder = np.clip((1.0 - pm) * 2.2 - 0.15, 0, 1)
            s = sulc.copy()
            for _ in range(2):
                s = W @ s
            s = np.clip((s - np.percentile(s, 2)) / (np.percentile(s, 98) - np.percentile(s, 2)), 0, 1)
            faces = np.hstack([np.full((len(tri), 1), 3), tri]).astype(np.int64)
            mesh = pv.PolyData(xyz - xyz.mean(0), faces)
            self.h[hemi] = dict(mesh=mesh, S=S.tocsr(), sulc=s.astype(np.float32), border=border.astype(np.float32), pborder=pborder.astype(np.float32), wall=np.asarray(S[:, 1000].todense()).ravel())
        assert sorted(used) == list(range(1000)), 'atlas names do not match the parcel table'
        ext = np.max([np.ptp(self.h[h]['mesh'].points, 0) for h in self.h], 0)
        self.half_w, self.half_h = ext[1] / 2, ext[2] / 2
        self._plotter = None

    def colors(self, hemi, values, cmap, vmin, vmax, borders=True, parcel_lines=0.0, shade=0.20, line=0.50):
        d = self.h[hemi]
        pal = np.zeros((1001, 3), np.float32)
        v = np.asarray(values, float)
        pal[:1000] = np.asarray(cmap(np.clip((v - vmin) / (vmax - vmin), 0, 1)))[:, :3]
        grey = np.array([0.74, 0.74, 0.75], np.float32)
        pal[1000] = grey
        rgb = np.asarray(d['S'] @ pal)
        s = d['sulc'][:, None]
        wall = d['wall'][:, None]
        rgb = rgb * (1.0 - (shade * (1 - wall) + 0.42 * wall) * s)
        if parcel_lines:
            rgb = rgb * (1.0 - parcel_lines * d['pborder'][:, None] * (1 - wall))
        if borders:
            rgb = rgb * (1.0 - line * d['border'][:, None])
        return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)

    def render(self, values, hemi, view, cmap, vmin, vmax, width=900, **kw):
        """RGBA image on a transparent background, cropped and downsampled to `width` pixels.  view: 'lateral' | 'medial'."""
        d = self.h[hemi]
        size = (2 * width + 80, int((2 * width + 80) * 0.74))
        mesh = d['mesh'].copy(deep=False)
        mesh.point_data['rgb'] = self.colors(hemi, values, cmap, vmin, vmax, **kw)
        p = pv.Plotter(off_screen=True, window_size=size, lighting='none')
        p.add_mesh(mesh, scalars='rgb', rgb=True, smooth_shading=True, ambient=0.34, diffuse=0.70, specular=0.07, specular_power=14, interpolate_before_map=True)
        side = {('lh', 'lateral'): -1, ('lh', 'medial'): 1, ('rh', 'lateral'): 1, ('rh', 'medial'): -1}[(hemi, view)]
        p.camera_position = [(600 * side, 0, 0), (0, 0, 0), (0, 0, 1)]
        p.enable_parallel_projection()
        p.camera.parallel_scale = max(self.half_h, self.half_w * size[1] / size[0]) * 1.04
        for off, k in (((-0.35, 0.45), 0.62), ((0.55, 0.15), 0.30), ((0.0, -0.6), 0.16)):
            light = pv.Light(light_type='camera light', intensity=k)
            light.position = (off[0], off[1], 1.0)
            p.add_light(light)
        p.enable_anti_aliasing('ssaa')
        img = p.screenshot(return_img=True, transparent_background=True)
        p.close()
        a = img[..., 3] > 8
        ys, xs = np.where(a.any(1))[0], np.where(a.any(0))[0]
        im = Image.fromarray(img[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]).convert('RGBa')
        h = int(round(im.height * width / im.width))
        return np.asarray(im.resize((width, h), Image.LANCZOS).convert('RGBA'))


def place(ax, img):
    ax.imshow(img, interpolation='antialiased', resample=True)
    ax.set_axis_off()
