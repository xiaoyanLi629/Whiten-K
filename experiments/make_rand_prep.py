# make_rand_prep.py (2026-11-30): the SECONDARY split of the q8 pre-registration (random folds over perturbations; report only).
# Same data as prep/, but folds are a random permutation of the universe genes modulo 5 (RandomState(0)) and every gene is its own
# cluster, so a held-out gene may have a close relative in the training set (the usual Perturb-seq split) and the bootstrap unit is the gene.
# Everything else is symlinked.  usage: python3 make_rand_prep.py BASE_PREP OUT_DIR
import os, sys
import numpy as np
BASE, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rows = [l.rstrip('\n').split('\t') for l in open(BASE + '/universe.tsv')]
head, body = rows[0], rows[1:]
perm = np.random.RandomState(0).permutation(len(body))
fold = perm % 5
with open(OUT + '/universe.tsv', 'w') as f:
    f.write('\t'.join(head) + '\n')
    for i, r in enumerate(body):
        f.write('\t'.join([r[0], r[1], str(i), str(int(fold[i])), r[4]]) + '\n')       # cluster = row index (one gene per cluster)
for fn in sorted(os.listdir(BASE)):
    if fn == 'universe.tsv':
        continue
    dst = '%s/%s' % (OUT, fn)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink('%s/%s' % (BASE, fn), dst)
print('random-split prep written: %d genes, fold sizes %s' % (len(body), np.bincount(fold, minlength=5).tolist()))
