# -*- coding: utf-8 -*-
"""perturb_train_shufb.py (2026-11-30; README q15): perturb_train_shuf.py plus --shuffle-block B: the permutation of the first R principal scores is restricted to contiguous blocks of B ranks (B = 0 or B >= R: the full permutation of q14; B = 1: the identity, i.e. the original task), which
titrates how much of the variance-rank / predictable-content alignment is destroyed.  Everything else is identical to perturb_train_shuf.py.

Original docstring of perturb_train_shuf.py: (2026-11-30; pre-specification log, q14): perturb_train_nfrac.py plus --rank-shuffle R: the first R principal scores of the standardised training target are permuted among the variance ranks and rescaled to the receiving rank's variance
(function rank_shuffle; training-row statistics only; the same linear map for every row), which keeps the variance spectrum and breaks the link between variance rank and predictable content.  The transformed test target is stored (y_te) because the analysis scores against it.
With --rank-shuffle 0 everything is identical to perturb_train_nfrac.py.

Original docstring of perturb_train_nfrac.py: (2026-11-30): perturb_train.py plus a training-set-size manipulation (q10).  EVERYTHING ELSE IS IDENTICAL to perturb_train.py:
--train-frac F keeps a random fraction F of the training rows of each phase (inner and final; seeded by --sub-seed, the fold and the phase); the inner-validation and test
rows are never subsampled; with --train-frac 1 the outputs equal those of perturb_train.py (regression-tested).  Original docstring follows.

perturb_train.py (2026-11-30): the Perturb-seq experiment of the pre-registration (q8, pre-specification log).

Derived line by line from the audited things_train.py (THINGS, q7); only what the new data require is changed.
For one (feature source, target cell line, outer fold) the script trains a one-hidden-layer MLP from the embedding of the perturbed gene to
the pseudo-bulk delta profile (6546 genes) with several loss metrics ("arms"), selects the number of epochs and the readout ridge on an
inner validation fold, retrains on all four training folds, refits the readout in closed form (ridge on the 1024-d hidden layer, all
outputs) and scores the outer test fold.  Everything that depends on the data (standardisation, principal components, cross-line
signal-to-noise directions) is computed from the training perturbations only.

Differences from things_train.py (each is a consequence of the data, not a tuning choice):
  * unit of the data = a perturbed gene (Ensembl id); folds, clusters and embeddings are the same for a gene in every line and source
    (perturb_prep.py).  Cross-fitting groups are the embedding clusters instead of the concepts.
  * "other subjects" -> "other cell lines": the cross-line signal of a training perturbation is the mean of the other lines' standardised
    delta profiles of the same gene (lines in which the gene has no profile contribute nothing; a perturbation without any other line
    takes part in the training and in the principal components but not in the estimation of the signal-to-noise basis).  The
    standardisation statistics and the profiles of the other lines are restricted to genes whose fold is a TRAINING fold of the phase.
  * 6546 outputs: the principal components come from the SVD of the centred training targets (identical to the eigendecomposition of the
    covariance; the 6546 x 6546 eigh is avoided); default whitened subspace P = 96 (about n_train / 12, as 256 was for THINGS).
  * cross-line ridge lambda grid extended to 1e8 (the input has 6546 dimensions, not 3000).
  * per-seed across-gene Pearson r of every test perturbation (`rd_pert_seed`, the "Pearson delta" secondary statistic) is saved.
arms: mse | pwK | snrK[pP] (P = 96 unless given) | snrwP.
usage: python3 -I perturb_train.py --prep DIR --source esm2|genept --line k562 --fold 0 --out DIR
           [--arms mse,pw32,snr32] [--seeds 0,1,2] [--eval-epochs 2,4,6,8,10,15,20,30,40,60,80,100] [--lr 1e-3] [--inner-only] [--device cuda]
"""
import argparse
import hashlib
import json
import os
import re
import time

import numpy as np
from scipy.linalg import eigh, svd   # must be imported BEFORE torch (see things_train.py: OMP error #179 with a conda scipy)
import torch
import torch.nn as nn

LINES = ['hepg2', 'jurkat', 'k562', 'rpe1']
LAMS_X = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8]      # cross-line ridge (dual form)
LAMS_R = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7]           # readout ridge on the hidden layer
HID = 1024
PDEF = 96                                              # default whitened-subspace size of the snr arms
ARMS13 = 'mse,pw8,pw16,pw32,pw64,pw128,snr8,snr16,snr32,snr64,snrw96,snr16p64,snr32p64'


def rank_shuffle(Yt, train_mask, R, seed, block=0):
    """q14: permute the first R principal scores of the standardised target among the variance ranks and rescale each to the variance of the rank that receives it, so that the
    variance spectrum is unchanged while the link between variance rank and predictable content is broken.  Basis, variances and the permutation come from the training rows only
    (the same linear map is applied to every row, test rows included)."""
    Ytr = Yt[train_mask]
    mu = Ytr.mean(0)
    _, S, Vt = svd(Ytr - mu, full_matrices=False)
    lam = S[:R] ** 2 / (Ytr.shape[0] - 1)
    U = Vt[:R].T
    rs = np.random.RandomState(seed)
    if block and 1 <= block < R:
        perm = np.concatenate([s0 + rs.permutation(min(block, R - s0)) for s0 in range(0, R, block)])      # permute inside contiguous blocks of ranks
    else:
        perm = rs.permutation(R)
    M = np.zeros((R, R))
    for j in range(R):
        M[perm[j], j] = np.sqrt(lam[j] / lam[perm[j]])           # new score j = old score perm[j] * sqrt(lam_j / lam_perm[j])
    T = (Yt - mu) @ U
    return Yt + (T @ (M - np.eye(R))) @ U.T


def log(m):
    print(time.strftime('%H:%M:%S') + ' ' + m, flush=True)


# ---------------------------------------------------------------- data
def load_universe(prep):
    rows = [l.rstrip('\n').split('\t') for l in open(prep + '/universe.tsv')][1:]
    return {r[0]: int(r[2]) for r in rows}, {r[0]: int(r[3]) for r in rows}      # cluster_of, fold_of


def load_line(prep, line):
    z = np.load('%s/%s_Y.npz' % (prep, line))
    return z['ids'].tolist(), z['delta'].astype(np.float64)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def resp_hash(prep):
    """provenance hash of the four response files (same function as in perturb_analyze.py)"""
    return hashlib.sha256(''.join(sha_file('%s/%s_Y.npz' % (prep, l)) for l in LINES).encode()).hexdigest()[:16]


def colr(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / (np.sqrt((a * a).sum(0) * (b * b).sum(0)) + 1e-12)


def rowr(a, b):
    """Pearson r across genes (columns) for every row"""
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)


def standardise_like(A, train_mask):
    """per-column z-score with the statistics of train_mask; a (nearly) constant column is left unscaled instead of being multiplied by 1e8"""
    sd = A[train_mask].std(0)
    return (A - A[train_mask].mean(0)) / np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)


def consensus(tgt_ids, others, fold_of, train_folds):
    """cross-line signal of every target-line perturbation: mean over the OTHER lines that profile the same gene of that line's delta profile
    standardised with the statistics of its training-fold genes.  Only training-fold genes of the other lines are ever touched.
    returns (C [n, q], cnt [n] = number of contributing lines)"""
    n, q = len(tgt_ids), next(iter(others.values()))[1].shape[1]
    C, cnt = np.zeros((n, q)), np.zeros(n)
    row = {g: i for i, g in enumerate(tgt_ids)}
    for o, (ids_o, D_o) in others.items():
        ftr = np.array([fold_of[g] in train_folds for g in ids_o])
        mu, sd = D_o[ftr].mean(0), D_o[ftr].std(0)
        sc = np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)
        for j, g in enumerate(ids_o):
            i = row.get(g)
            if ftr[j] and i is not None:
                C[i] += (D_o[j] - mu) / sc
                cnt[i] += 1
    return C / np.maximum(cnt, 1)[:, None], cnt


# ---------------------------------------------------------------- bases from training perturbations only
def _cv_paths(Xtr, Ytr, groups_tr, seed):
    """out-of-fold dual-ridge predictions for every lambda in LAMS_X, cluster-grouped 5-fold CV with partition seed `seed`"""
    tc = np.array(sorted(set(groups_tr.tolist())))
    inner = {c: i % 5 for i, c in enumerate(tc[np.random.RandomState(seed).permutation(len(tc))])}
    g = np.array([inner[c] for c in groups_tr.tolist()])
    P = np.zeros((len(LAMS_X), len(Ytr), Ytr.shape[1]))
    for k in range(5):
        a, b = g != k, g == k
        K = Xtr[a] @ Xtr[a].T
        w, Q = eigh(K)
        w = np.maximum(w, 0)
        QtY = Q.T @ Ytr[a]
        KxQ = (Xtr[b] @ Xtr[a].T) @ Q
        for i, lam in enumerate(LAMS_X):
            P[i, b] = KxQ @ (QtY / (w + lam)[:, None])
    return P


def ridge_cf(Xtr, Ytr, groups_tr, seed, n_rep=3):
    """cross-fitted predictions of Ytr from Xtr; lambda = argmax of the CV curve averaged over n_rep different cluster partitions; the returned
    predictions are the mean of the n_rep out-of-fold predictions at that lambda"""
    Ps = [_cv_paths(Xtr, Ytr, groups_tr, seed + 1000 * r) for r in range(n_rep)]
    curve = np.mean([[float(np.mean(colr(P[i], Ytr))) for i in range(len(LAMS_X))] for P in Ps], 0)
    best = int(np.argmax(curve))
    return np.mean([P[best] for P in Ps], 0), LAMS_X[best], curve


def build_bases(Ytr, has, Xo, groups, seed, Pset=(PDEF,)):
    """Ytr (n,q): standardised target of ALL training perturbations; has (n,) bool: rows with a cross-line consensus; Xo (n_has,q): the consensus
    of those rows; groups (n_has,): their embedding clusters.  The principal components use all rows; the signal-to-noise bases the rows in `has`."""
    n = Ytr.shape[0]
    assert max(Pset) < n, 'the whitened subspace needs P < n_train - 1 (the centred targets have rank n_train - 1)'
    _, S, Vt = svd(Ytr - Ytr.mean(0), full_matrices=False)
    ev, U = np.maximum(S ** 2 / (n - 1), 1e-9), Vt.T                    # descending; identical to eigh(np.cov(Ytr.T)) on the non-null part
    Yh = Ytr[has]
    Yh = Yh - Yh.mean(0)          # the dual ridge has no intercept: centre target and input over exactly the rows it uses (audit B6; the audited
    Xo = Xo - Xo.mean(0)          # reference had them centred over exactly its rows).  Covariances below are unaffected by the shift.
    Pcf, lam, curve = ridge_cf(Xo, Yh, groups, seed)
    out = dict(pca_ev=ev, pca_U=U, xlam=lam, xcurve=curve, n_has=int(has.sum()))
    for Pn in Pset:
        Wh = U[:, :Pn] / np.sqrt(ev[:Pn])
        Zp, Zy = Pcf @ Wh, Yh @ Wh
        Cs = np.cov(Zp.T)
        Cr = np.cov((Zy - Zp).T)
        Cr = Cr + 1e-3 * np.trace(Cr) / Pn * np.eye(Pn)
        mu, Wv = eigh(Cs, Cr)
        o = np.argsort(mu)[::-1]
        out['snr_mu_P%d' % Pn] = mu[o]
        out['snr_V_P%d' % Pn] = Wh @ Wv[:, o]
    return out


def parse_arm(arm):
    """validate an arm name before any heavy work"""
    if arm == 'mse':
        return 'mse', 0, 0
    m = re.match(r'^(pw|snr|snrw)(\d+)(?:p(\d+))?$', arm)
    if m is None:
        raise ValueError('bad arm name %r' % arm)
    fam, K, Pn = m.group(1), int(m.group(2)), int(m.group(3) or PDEF)
    if K < 1 or Pn < 1:
        raise ValueError('arm %s asks for no directions' % arm)
    if (fam == 'pw' and K > 256) or (fam == 'snr' and K > Pn) or (fam == 'snrw' and m.group(3)):
        raise ValueError('arm %s asks for more directions than exist or has a malformed P' % arm)
    return fam, K, Pn


def arm_metric(arm, B):
    """returns (V [q,K] numpy or None, w [K] numpy or None)"""
    fam, K, Pn = parse_arm(arm)
    if fam == 'mse':
        return None, None
    if fam == 'pw':
        assert K < B['pca_U'].shape[1], 'pw%d needs more training perturbations than available (rank is n_train - 1)' % K
        return B['pca_U'][:, :K] / np.sqrt(B['pca_ev'][:K]), None
    if fam == 'snr':
        return B['snr_V_P%d' % Pn][:, :K], None
    mu = B['snr_mu_P%d' % K][:K]                     # snrw<P>: Wiener weights over all P directions
    w = np.maximum(mu, 0) / (1 + np.maximum(mu, 0))
    return B['snr_V_P%d' % K][:, :K], w / w.mean()


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, d, q):
        super().__init__()
        self.ln, self.fc1, self.act, self.drop, self.fc2 = nn.LayerNorm(d), nn.Linear(d, HID), nn.GELU(), nn.Dropout(0.1), nn.Linear(HID, q)

    def hidden(self, x):
        return self.act(self.fc1(self.ln(x)))

    def forward(self, x):
        return self.fc2(self.drop(self.hidden(x)))


def tcol_r(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / ((a * a).sum(0) * (b * b).sum(0)).sqrt().clamp_min(1e-12)


def refit(Htr, Ytr, Hev_list):
    """closed-form ridge readout for every LAMS_R; returns list over Hev of [len(LAMS_R), n_ev, q]"""
    mh, my = Htr.mean(0), Ytr.mean(0)
    A, Yc = Htr - mh, Ytr - my
    w, Q = torch.linalg.eigh(A.T @ A)
    QtAY = Q.T @ (A.T @ Yc)
    outs = []
    for H in Hev_list:
        HQ = (H - mh) @ Q
        outs.append(torch.stack([HQ @ (QtAY / (w + lam).unsqueeze(1)) + my for lam in LAMS_R]))
    return outs


def train_run(Xtr, Ytr, V, w, seed, epochs, eval_epochs, Xev=None, Yev=None, dev='cpu', lr=1e-3):
    """returns (net, curve) where curve[e_idx, lam_idx] = inner-validation mean r at the epochs in eval_epochs (if Xev given)"""
    torch.manual_seed(seed)
    net = Net(Xtr.shape[1], Ytr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    n = Xtr.shape[0]
    Vt = None if V is None else torch.tensor(V, dtype=torch.float32, device=dev)
    wt = None if w is None else torch.tensor(w, dtype=torch.float32, device=dev)
    curve = []
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            err = Ytr[idx] - net(Xtr[idx])
            if Vt is None:
                loss = (err ** 2).mean()
            else:
                e = err @ Vt
                loss = (e ** 2).mean() if wt is None else ((e ** 2) * wt).sum(1).mean() / wt.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if Xev is not None and ep in eval_epochs:
            net.eval()
            with torch.no_grad():
                P, = refit(net.hidden(Xtr), Ytr, [net.hidden(Xev)])
                curve.append([float(tcol_r(P[k], Yev).mean()) for k in range(len(LAMS_R))])
    return net, np.array(curve)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prep', required=True)
    ap.add_argument('--source', required=True, choices=['esm2', 'genept'])
    ap.add_argument('--line', required=True, choices=LINES)
    ap.add_argument('--fold', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default=ARMS13)
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--eval-epochs', default='2,4,6,8,10,15,20,30,40,60,80,100')
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--inner-only', action='store_true',
                    help='learning-rate selection: inner phase only; no final model, the outer test fold is never scored, nothing is written')
    ap.add_argument('--train-frac', type=float, default=1.0, help='fraction of the training rows kept in each phase (q10)')
    ap.add_argument('--sub-seed', type=int, default=0)
    ap.add_argument('--rank-shuffle', type=int, default=0, help='q14: shuffle the first R principal scores among the variance ranks (0 = off)')
    ap.add_argument('--shuffle-block', type=int, default=0, help='q15: permute only inside blocks of this many ranks (0 = the full permutation, 1 = identity)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    dev = a.device
    env = 'device=%s torch=%s numpy=%s cuda_available=%s' % (dev, torch.__version__, np.__version__, torch.cuda.is_available())
    log(env)
    arms, seeds = a.arms.split(','), [int(x) for x in a.seeds.split(',')]
    for m in arms:
        parse_arm(m)
    ev_ep = sorted(set(int(x) for x in a.eval_epochs.split(',')))
    os.makedirs(a.out, exist_ok=True)
    line, f = a.line, a.fold
    cfg = json.dumps(dict(shuffle_block=a.shuffle_block, rank_shuffle=a.rank_shuffle, train_frac=a.train_frac, sub_seed=a.sub_seed, lr=a.lr, seeds=seeds, eval_epochs=ev_ep, hid=HID, source=a.source, line=line, pdef=PDEF, lams_r=LAMS_R, lams_x=LAMS_X,
                          universe_sha=hashlib.sha256(open(a.prep + '/universe.tsv', 'rb').read()).hexdigest()[:16],
                          resp_sha=resp_hash(a.prep),
                          feat_sha=hashlib.sha256(open('%s/feat_%s.npz' % (a.prep, a.source), 'rb').read()).hexdigest()[:16],
                          code=hashlib.sha256(open(__file__, 'rb').read()).hexdigest()[:12]), sort_keys=True)

    def outpath(arm):
        return '%s/%s_%s_f%d_%s.npz' % (a.out, a.source, line, f, arm)

    def is_done(arm):
        if not os.path.exists(outpath(arm)):
            return False
        try:
            return np.load(outpath(arm))['cfg'].item() == cfg
        except Exception:                      # torn, truncated or old-format file: recompute
            return False
    todo = arms if a.inner_only else [m for m in arms if not is_done(m)]
    if not todo:
        log('ALL_OUTPUTS_PRESENT %s %s f%d: nothing to do' % (a.source, line, f))
        return
    cluster_of, fold_of = load_universe(a.prep)
    ids, Yall = load_line(a.prep, line)
    others = {o: load_line(a.prep, o) for o in LINES if o != line}
    fz = np.load('%s/feat_%s.npz' % (a.prep, a.source))
    fx = {g: i for i, g in enumerate(fz['ids'].tolist())}
    Xf = fz['X'][[fx[g] for g in ids]].astype(np.float64)
    assert np.isfinite(Xf).all() and np.isfinite(Yall).all()
    fold = np.array([fold_of[g] for g in ids])
    clus = np.array([cluster_of[g] for g in ids])
    te = fold == f
    iv = fold == (f + 1) % 5
    full_tr = ~te
    in_tr = ~te & ~iv

    def subsample(mask, frac, seed):
        """random subset of the True rows of `mask` (frac of them); the same call always gives the same rows"""
        if frac >= 1.0:
            return mask
        idx = np.where(mask)[0]
        keep = np.random.RandomState(seed).choice(idx, size=int(round(frac * len(idx))), replace=False)
        m = np.zeros_like(mask)
        m[keep] = True
        return m
    in_tr = subsample(in_tr, a.train_frac, 1000 * a.sub_seed + 10 * f + 1)
    full_tr = subsample(full_tr, a.train_frac, 1000 * a.sub_seed + 10 * f + 2)
    Pset = sorted(set([PDEF] + [int(m.group(3)) for m in (re.match(r'^(pw|snr|snrw)(\d+)(?:p(\d+))?$', x) for x in todo) if m and m.group(3)]
                      + [int(re.match(r'^snrw(\d+)$', x).group(1)) for x in todo if x.startswith('snrw')]))
    log('%s %s f%d: %d perturbations, %d outputs, %d features; train/inner-val/test = %d/%d/%d; P set %s' % (
        a.source, line, f, len(ids), Yall.shape[1], Xf.shape[1], int(in_tr.sum()), int(iv.sum()), int(te.sum()), Pset))

    def prep(train_mask):
        """standardise features and targets with the statistics of train_mask; build bases from train_mask only"""
        z = lambda A: standardise_like(A, train_mask)
        Yt, X = z(Yall), z(Xf)
        if a.rank_shuffle:
            Yt = rank_shuffle(Yt, train_mask, a.rank_shuffle, 20261130 + f, a.shuffle_block)
        C, cnt = consensus(ids, others, fold_of, set(fold[train_mask].tolist()))
        has = train_mask & (cnt > 0)
        B = build_bases(Yt[train_mask], has[train_mask], C[has], clus[has], 100 + f, Pset)
        B['mean_lines'] = float(cnt[has].mean())
        return X, Yt, B

    t0 = time.time()
    X1, Y1, B1 = prep(in_tr)       # inner phase: nothing from the inner-validation or test folds enters
    if not a.inner_only:
        X2, Y2, B2 = prep(full_tr)     # final phase: nothing from the test fold enters
    Bl = B1 if a.inner_only else B2
    log('bases built (%.0fs); rows with a cross-line signal %s (mean lines %.2f); cross-line ridge lambda inner %g / final %s; snr mu P%d [1,10,32,64] = %s' % (
        time.time() - t0, '%d/%d' % (B1['n_has'], int(in_tr.sum())) if a.inner_only else '%d/%d' % (B2['n_has'], int(full_tr.sum())), Bl['mean_lines'], B1['xlam'],
        'n/a' if a.inner_only else '%g' % B2['xlam'], PDEF, np.round(Bl['snr_mu_P%d' % PDEF][[0, 9, 31, 63]], 3).tolist()))
    for Bx in ([B1] if a.inner_only else [B1, B2]):
        if Bx['xlam'] in (LAMS_X[0], LAMS_X[-1]):
            log('  boundary hit: cross-line ridge lambda %g' % Bx['xlam'])
    T = lambda A: torch.tensor(A, dtype=torch.float32, device=dev)
    for arm in todo:
        V1, w1 = arm_metric(arm, B1)
        if not a.inner_only:
            V2, w2 = arm_metric(arm, B2)
        preds, rs, rds, eps, lams, inners, curves = [], [], [], [], [], [], []
        for sd in seeds:
            _, curve = train_run(T(X1[in_tr]), T(Y1[in_tr]), V1, w1, sd, max(ev_ep), set(ev_ep), T(X1[iv]), T(Y1[iv]), dev, a.lr)
            ie, il = np.unravel_index(int(np.argmax(curve)), curve.shape)
            best_ep, best_lam, inner_r = ev_ep[ie], il, float(curve[ie, il])
            if il in (0, len(LAMS_R) - 1) or ie in (0, len(ev_ep) - 1):
                log('  boundary hit: arm %s seed %d epoch-idx %d/%d lam-idx %d/%d' % (arm, sd, ie, len(ev_ep) - 1, il, len(LAMS_R) - 1))
            if a.inner_only:
                log('  %-10s [inner-only lr=%g seed %d] best epoch %d of grid %s, lam-idx %d, inner-val r %.4f; best-lam r by epoch %s' % (
                    arm, a.lr, sd, best_ep, ev_ep, il, inner_r, np.round(curve.max(1), 4).tolist()))
                continue
            net, _ = train_run(T(X2[full_tr]), T(Y2[full_tr]), V2, w2, sd, best_ep, set(), None, None, dev, a.lr)
            net.eval()
            with torch.no_grad():
                P, = refit(net.hidden(T(X2[full_tr])), T(Y2[full_tr]), [net.hidden(T(X2[te]))])
                pt = P[best_lam]
                r = float(tcol_r(pt, T(Y2[te])).mean())
            pn = pt.cpu().numpy()
            preds.append(pn)
            rs.append(r)
            rds.append(rowr(pn.astype(np.float64), Y2[te]))
            eps.append(best_ep)
            lams.append(best_lam)
            inners.append(inner_r)
            curves.append(curve)
        if a.inner_only:
            continue
        zs = lambda A: (A - A.mean(0)) / (A.std(0) + 1e-12)
        pm = np.mean([zs(p) for p in preds], 0)      # equal weight per seed, independent of each seed's readout lambda and prediction scale
        r_ens = float(np.mean(colr(pm, Y2[te])))
        assert np.isfinite(pm).all() and np.isfinite(rs).all() and np.isfinite(inners).all(), 'non-finite result for %s: not written' % arm
        tmp = '%s.tmp%d.npz' % (outpath(arm)[:-4], os.getpid())      # write-then-rename: a killed process never leaves a half file
        np.savez_compressed(tmp, pred_seed=np.stack(preds).astype(np.float16), r_seed=np.array(rs), r_ens=r_ens, rd_pert_seed=np.stack(rds),
                            best_epoch=np.array(eps), best_lam=np.array(lams), lams_r=np.array(LAMS_R), inner_r=np.array(inners),
                            inner_curve=np.stack(curves), test_idx=np.where(te)[0], y_te=(Y2[te].astype(np.float16) if a.rank_shuffle else np.zeros(1, np.float16)), test_ids=np.array(ids)[te], lr=a.lr,
                            xlam=np.array([B1['xlam'], B2['xlam']]), cfg=np.array(cfg), env=np.array(env))
        os.replace(tmp, outpath(arm))
        log('  %-10s test r per seed %s  ensemble %.4f  pearson-delta %.4f | epochs %s lam-idx %s inner-val r %s  (%.0fs)' % (
            arm, np.round(rs, 4).tolist(), r_ens, float(np.mean(rds)), eps, lams, np.round(inners, 4).tolist(), time.time() - t0))
    log('PERTURB_%s_DONE %s %s f%d' % ('INNER_ONLY' if a.inner_only else 'TRAIN', a.source, line, f))


if __name__ == '__main__':
    main()
