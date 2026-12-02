# make_perturbed.py (2026-11-30): leakage test data for perturb_train.py.  Builds perturbed copies of the prep directory in which the
# rows of the TEST fold (or of the inner-validation fold) of the target line / of the other lines / the features of the test genes are replaced by
# garbage.  Originals untouched; unchanged files are symlinked.  usage: python3 make_perturbed.py BASE_PREP OUT_DIR TARGET_LINE OUTER_FOLD
import os, sys
import numpy as np
BASE, OUT, TGT, F = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
V = (F + 1) % 5
LINES = ['hepg2', 'jurkat', 'k562', 'rpe1']
rows = [l.rstrip('\n').split('\t') for l in open(BASE + '/universe.tsv')][1:]
fold_of = {r[0]: int(r[3]) for r in rows}
rng = np.random.RandomState(20261130)
garbage = lambda shape: (rng.standard_normal(shape) * 5.0 + 3.0).astype(np.float32)


def make(tag, lines=(), k=None, feat_k=None):
    d = '%s/%s' % (OUT, tag)
    os.makedirs(d, exist_ok=True)
    n_changed = {}
    for fn in sorted(os.listdir(BASE)):
        src, dst = '%s/%s' % (BASE, fn), '%s/%s' % (d, fn)
        if os.path.lexists(dst):
            os.remove(dst)
        if fn.endswith('_Y.npz') and fn[:-6] in lines:
            z = np.load(src)
            kw = {key: z[key] for key in z.files}
            ids = kw['ids'].tolist()
            m = np.array([fold_of[g] == k for g in ids])
            kw['delta'] = kw['delta'].copy()
            kw['delta'][m] = garbage((int(m.sum()), kw['delta'].shape[1]))
            np.savez(dst, **kw)
            n_changed[fn] = int(m.sum())
        elif fn.startswith('feat_') and feat_k is not None:
            z = np.load(src)
            kw = {key: z[key] for key in z.files}
            m = np.array([fold_of[g] == feat_k for g in kw['ids'].tolist()])
            kw['X'] = kw['X'].copy()
            kw['X'][m] = garbage((int(m.sum()), kw['X'].shape[1]))
            np.savez(dst, **kw)
            n_changed[fn] = int(m.sum())
        else:
            os.symlink(src, dst)
    print('%-10s changed rows %s' % (tag, n_changed))


others = [l for l in LINES if l != TGT]
make('base')
make('tgt_test', [TGT], F)
make('oth_test', others, F)
make('tgt_iv', [TGT], V)
make('oth_iv', others, V)
make('feat_test', feat_k=F)
make('feat_iv', feat_k=V)
