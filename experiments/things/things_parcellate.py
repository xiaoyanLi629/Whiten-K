# -*- coding: utf-8 -*-
"""things_parcellate.py (2026-11-29)

Average the CNeuroMod-THINGS image-level betas (MNI152NLin2009cAsym, desc-zscore) inside the 1000 Schaefer parcels used
by the Algonauts 2025 data (the same atlas file, 97x115x97 grid at 2 mm), so that the second dataset has exactly the
target format of the first one: one 1000-dimensional vector per image.

usage: python3 -I things_parcellate.py STAGE_DIR ATLAS_NII OUT_DIR SUBJECT
Output: OUT_DIR/sub-XX_things_schaefer1000.npz  (names, Y[n,1000] float32, num_reps, blanks, vox_per_parcel, nc_parcel, meta json)
The voxel order inside 'betas' is taken to be the C-order of the nonzero voxels of the mask stored in the same file; it is
checked against the independent noise-ceiling map (the across-image standard deviation of a voxel should correlate with it).
"""
import json
import os
import re
import sys
import time

import h5py
import nibabel as nib
import numpy as np


def main():
    stage, atlas_path, outdir, sub = sys.argv[1:5]
    os.makedirs(outdir, exist_ok=True)
    pre = os.path.join(stage, 'sub-%s_task-things_space-MNI152NLin2009cAsym_' % sub)
    h5p = pre + 'model-fitHrfGLMdenoiseRR_stat-imageBetas_desc-zscore_statseries.h5'
    ncp = pre + 'model-fitHrfGLMdenoiseRR_stat-noiseCeilings_statmap.nii.gz'
    f = h5py.File(h5p, 'r')
    ma = f['mask_array'][...] > 0
    mf = f['mask_affine'][...]
    at = nib.load(atlas_path)
    a = np.asarray(at.dataobj).astype(np.int64)
    assert a.shape == ma.shape and np.allclose(at.affine, mf), 'atlas grid differs from the beta mask grid'
    lab = a[ma]
    cnt = np.bincount(lab, minlength=1001)[1:].astype(np.float64)
    assert (cnt > 0).all(), 'empty parcel'
    names = sorted(k for k in f.keys() if isinstance(f[k], h5py.Group))
    n = len(names)
    nvox = int(ma.sum())
    Y = np.zeros((n, 1000), np.float32)
    num_reps = np.zeros(n, np.int64)
    blanks = np.zeros(n, np.int64)
    s1 = np.zeros(nvox, np.float64)
    s2 = np.zeros(nvox, np.float64)
    t0 = time.time()
    for i, nm in enumerate(names):
        b = f[nm]['betas'][...].astype(np.float64)
        assert b.size == nvox, (nm, b.size, nvox)
        s1 += b
        s2 += b * b
        Y[i] = (np.bincount(lab, weights=b, minlength=1001)[1:] / cnt).astype(np.float32)
        num_reps[i] = int(f[nm]['num_reps'][0])
        blanks[i] = int(f[nm]['blanks'][0])
        if i % 500 == 0:
            print('  %s %d/%d  %.0fs' % (sub, i, n, time.time() - t0), flush=True)
    sd = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0))
    nc = np.asarray(nib.load(ncp).dataobj).astype(np.float64)
    nc_vox = nc[ma]
    ok = np.isfinite(nc_vox) & np.isfinite(sd)
    corr_nc_sd = float(np.corrcoef(nc_vox[ok], sd[ok])[0, 1])
    # a deliberately wrong ordering as a negative control
    rng = np.random.RandomState(0)
    corr_perm = float(np.corrcoef(nc_vox[ok], sd[ok][rng.permutation(ok.sum())])[0, 1])
    nc_parcel = (np.bincount(lab, weights=np.nan_to_num(nc_vox), minlength=1001)[1:] / cnt).astype(np.float32)
    meta = dict(subject=sub, n_images=n, n_voxels=nvox, voxels_in_atlas=int((lab > 0).sum()),
                parcels=1000, vox_per_parcel_min=int(cnt.min()), vox_per_parcel_max=int(cnt.max()),
                corr_noiseceiling_vs_across_image_sd=corr_nc_sd, corr_with_shuffled_order=corr_perm,
                num_reps_counts={str(k): int((num_reps == k).sum()) for k in np.unique(num_reps)},
                concepts=len(set(re.sub(r'_\d+[a-z]$', '', x) for x in names)),
                source=os.path.basename(h5p), seconds=round(time.time() - t0, 1))
    out = os.path.join(outdir, 'sub-%s_things_schaefer1000.npz' % sub)
    np.savez_compressed(out, names=np.array(names), Y=Y, num_reps=num_reps, blanks=blanks,
                        vox_per_parcel=cnt.astype(np.int64), nc_parcel=nc_parcel, meta=np.array(json.dumps(meta)))
    print(json.dumps(meta, indent=1))
    print('wrote', out, os.path.getsize(out) // 1024, 'KB')


if __name__ == '__main__':
    main()
