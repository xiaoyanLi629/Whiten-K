# Build perturbed copies of things_parc and of the proxy feature file in the scratch directory (originals untouched).
import sys, os, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/audit/leakage/code')
import things_train as tt
S = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad'
PARC = S + '/things_parc'
FEAT = S + '/things/proxy_feat.npz'
OUT = S + '/audit/leakage/data'
os.makedirs(OUT, exist_ok=True)
TGT, F = '01', 0
V = (F + 1) % 5
common, Y, concepts, fold = tt.load_parc(PARC)
cidx = {n: i for i, n in enumerate(common)}
rng = np.random.RandomState(20261129)

def garbage(shape, scale=5.0, shift=3.0):
    return (rng.standard_normal(shape) * scale + shift).astype(np.float32)

def perturb_parc(tag, subs, rowmask_fn):
    """copy PARC to OUT/tag, replacing Y rows (per subject in subs) where rowmask_fn(name)->bool by garbage"""
    d = '%s/parc_%s' % (OUT, tag)
    os.makedirs(d, exist_ok=True)
    stats = {}
    for s in tt.SUBS:
        z = np.load('%s/sub-%s_things_schaefer1000.npz' % (PARC, s))
        kw = {k: z[k] for k in z.files}
        if s in subs:
            names = kw['names'].tolist()
            rows = np.array([i for i, n in enumerate(names) if rowmask_fn(n)])
            Yn = kw['Y'].copy()
            Yn[rows] = garbage((len(rows), Yn.shape[1]))
            kw['Y'] = Yn
            stats[s] = len(rows)
        np.savez('%s/sub-%s_things_schaefer1000.npz' % (d, s), **kw)
    print('parc_%s: rows replaced per subject %s' % (tag, stats))
    return d

in_fold = lambda k: (lambda n: n in cidx and fold[cidx[n]] == k)
others = [s for s in tt.SUBS if s != TGT]
perturb_parc('tgt_test', [TGT], in_fold(F))
perturb_parc('oth_test', others, in_fold(F))
perturb_parc('tgt_iv', [TGT], in_fold(V))
perturb_parc('oth_iv', others, in_fold(V))
perturb_parc('nonshared', tt.SUBS, lambda n: n not in cidx)      # images that are not in the 3823 shared images

def perturb_feat(tag, k):
    z = np.load(FEAT)
    kw = {key: z[key] for key in z.files}
    nm = kw['names'].tolist()
    assert nm == common, 'proxy feature rows are in the order of the common list'
    rows = np.where(fold == k)[0]
    X = kw['X'].copy()
    X[rows] = garbage((len(rows), X.shape[1]))
    kw['X'] = X
    p = '%s/feat_%s.npz' % (OUT, tag)
    np.savez(p, **kw)
    print('feat_%s: rows replaced %d' % (tag, len(rows)))
perturb_feat('test', F)
perturb_feat('iv', V)
print('test fold rows', int((fold == F).sum()), 'iv fold rows', int((fold == V).sum()))
