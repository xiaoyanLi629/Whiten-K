# -*- coding: utf-8 -*-
"""perturb_prep.py (2026-11-30): data preparation of the Perturb-seq experiment (q8).  Reads ONLY already-present public data
(pseudo-bulk profiles written by perturb_pseudobulk.py, the symbol-to-Ensembl map of the h5ad, two gene-embedding matrices of the
unified embedding hub); no response value is used to build the folds.

universe  = perturbed genes that have an embedding in BOTH sources and a pseudo-bulk profile (>= 30 cells) in at least one line
clusters  = k-means (k = 100, n_init = 10, random_state = 0) on the first 50 principal components of the per-dimension standardised ESM2
            embedding of the universe (embedding only; no response)
folds     = clusters assigned to 5 outer folds by longest-processing-time balancing on cluster size (ties: lower cluster id, lower fold)
            -> a gene has the same fold, cluster and embedding in every line and source
outputs in OUT: universe.tsv, feat_esm2.npz, feat_genept.npz, <line>_Y.npz, prep_meta.json
usage: python3 perturb_prep.py [OUT]
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
import sklearn

D = '${PROJECT}/external_data/perturb4'
H = '${EMBEDDINGS}'
OUT = sys.argv[1] if len(sys.argv) > 1 else D + '/prep'
LINES = ['hepg2', 'jurkat', 'k562', 'rpe1']
SOURCES = {'esm2': 'esm2', 'genept': 'genept_ada'}      # our name -> hub folder
K_CLUST, N_PC, N_FOLD = 100, 50, 5


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()[:16]


def read_emb(folder):
    d = '%s/%s' % (H, folder)
    ids = [x for x in open(d + '/genes.tsv').read().split('\n') if x][1:]      # first line is the header "ensembl_gene_id"
    X = np.load(d + '/embeddings.npz')['embeddings'].astype(np.float32)
    assert len(ids) == X.shape[0] and len(set(ids)) == len(ids), (folder, len(ids), X.shape)
    assert np.isfinite(X).all()
    return ids, X


def main():
    os.makedirs(OUT, exist_ok=True)
    gm = pd.read_csv(D + '/obs_gene_map.tsv', sep='\t')
    assert gm['gene'].is_unique and gm['gene_id'].is_unique
    sym2id = dict(zip(gm['gene'], gm['gene_id']))
    id2sym = dict(zip(gm['gene_id'], gm['gene']))
    emb = {s: read_emb(f) for s, f in SOURCES.items()}
    have = set(emb['esm2'][0]) & set(emb['genept'][0])
    P = {}
    genes_ref = None
    for l in LINES:
        z = np.load('%s/%s_pseudobulk.npz' % (D, l), allow_pickle=True)
        names = [str(x) for x in z['names']]
        ids = np.array([sym2id[n] for n in names])
        assert len(set(ids)) == len(ids) and np.isfinite(z['delta']).all()
        g = [str(x) for x in z['genes']]
        if genes_ref is None:
            genes_ref = g
        assert g == genes_ref, 'output gene lists differ between lines'
        P[l] = dict(ids=ids, delta=z['delta'], ncell=z['n_cells'], ctrl_cells=int(z['ctrl_cells']), names=np.array(names))
    union = set().union(*[set(P[l]['ids']) for l in LINES])
    universe = sorted(union & have)
    print('perturbed genes in any line %d; with embeddings in both sources %d (dropped %d)' % (len(union), len(universe), len(union) - len(universe)))
    uidx = {g: i for i, g in enumerate(universe)}

    # ---- features of the universe (embedding order = universe order)
    feats = {}
    for s in SOURCES:
        ids, X = emb[s]
        ix = {g: i for i, g in enumerate(ids)}
        feats[s] = X[[ix[g] for g in universe]]
        np.savez_compressed('%s/feat_%s.npz' % (OUT, s), ids=np.array(universe), X=feats[s])
    # ---- clusters and folds from the ESM2 embedding only
    Z = feats['esm2'].astype(np.float64)
    sd = Z.std(0)
    Z = (Z - Z.mean(0)) / np.where(sd > 1e-8, sd, 1.0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    PC = Z @ Vt[:N_PC].T
    km = KMeans(n_clusters=K_CLUST, n_init=10, random_state=0).fit(PC)
    lab = km.labels_.astype(int)
    size = np.bincount(lab, minlength=K_CLUST)
    order = sorted(range(K_CLUST), key=lambda c: (-int(size[c]), c))
    load = [0] * N_FOLD
    fold_of_cluster = {}
    for c in order:
        f = min(range(N_FOLD), key=lambda k: (load[k], k))
        fold_of_cluster[c] = f
        load[f] += int(size[c])
    fold = np.array([fold_of_cluster[c] for c in lab])
    print('clusters: sizes min %d median %d max %d; fold loads %s' % (size.min(), int(np.median(size)), size.max(), load))
    # ---- the per-line response files
    meta = dict(sklearn=sklearn.__version__, numpy=np.__version__, k=K_CLUST, n_pc=N_PC, n_universe=len(universe), cluster_sizes=size.tolist(), fold_loads=load, lines={},
                inputs=dict(obs_gene_map=sha(D + '/obs_gene_map.tsv'), **{'pseudobulk_' + l: sha('%s/%s_pseudobulk.npz' % (D, l)) for l in LINES},
                            **{'emb_' + s: sha('%s/%s/embeddings.npz' % (H, f)) for s, f in SOURCES.items()}))
    in_lines = {g: [] for g in universe}
    for l in LINES:
        p = P[l]
        keep = np.array([g in uidx for g in p['ids']])
        order_l = np.argsort(p['ids'][keep])
        ids = p['ids'][keep][order_l]
        delta = p['delta'][keep][order_l].astype(np.float32)
        ncell = p['ncell'][keep][order_l]
        for g in ids:
            in_lines[g].append(l)
        np.savez_compressed('%s/%s_Y.npz' % (OUT, l), ids=ids, names=np.array([id2sym[g] for g in ids]), delta=delta, ncell=ncell, genes=np.array(genes_ref),
                            ctrl_cells=P[l]['ctrl_cells'])
        fl = np.array([fold[uidx[g]] for g in ids])
        meta['lines'][l] = dict(n=int(len(ids)), per_fold=np.bincount(fl, minlength=N_FOLD).tolist(), median_cells=int(np.median(ncell)), min_cells=int(ncell.min()))
        print('%-7s %d perturbations (dropped %d without embeddings); per fold %s; q = %d outputs' % (l, len(ids), int((~keep).sum()), meta['lines'][l]['per_fold'], delta.shape[1]))
    uni = pd.DataFrame(dict(ensg=universe, symbol=[id2sym[g] for g in universe], cluster=lab, fold=fold, lines=[','.join(in_lines[g]) for g in universe]))
    uni.to_csv(OUT + '/universe.tsv', sep='\t', index=False)
    meta['universe_sha'] = sha(OUT + '/universe.tsv')
    meta['overlap'] = {str(k): int(v) for k, v in uni['lines'].str.count(',').add(1).value_counts().sort_index().items()}
    json.dump(meta, open(OUT + '/prep_meta.json', 'w'), indent=1)
    print('lines per gene (number of genes): %s' % meta['overlap'])
    print('PERTURB_PREP_DONE universe sha %s' % meta['universe_sha'])


if __name__ == '__main__':
    main()
