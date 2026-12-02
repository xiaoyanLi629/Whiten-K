# epoch_edge.py: share of (cell, seed) runs whose selected epoch is at the upper end of the grid (100), per arm, for several q8-type output directories
import sys, glob
import numpy as np
P0 = '${PROJECT}/outputs/perturb'
for d in ('q8', 'q8_alt', 'q8_alt_lo'):
    res = {}
    for f in glob.glob('%s/%s/*_f?_*.npz' % (P0, d)):
        arm = f.split('_f')[-1][2:-4]
        src = f.split('/')[-1].split('_')[0]
        z = np.load(f)
        be = z['best_epoch']
        res.setdefault((src, arm), []).extend(be.tolist())
    print('==', d)
    for src in ('esm2', 'genept'):
        arms = ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'snr16', 'snr32', 'snr64']
        print('  %-7s ' % src + ' '.join('%s:%3.0f%%/%3d' % (a, 100 * np.mean(np.array(res[(src, a)]) == 100), np.median(res[(src, a)])) for a in arms if (src, a) in res))
