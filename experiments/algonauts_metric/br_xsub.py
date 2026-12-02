#!/usr/bin/env python
"""(2026-11-13) cross-subject structure of the fMRI targets for one validation fold.  Read-only with respect to existing files.

    python br_xsub.py FOLD            FOLD 5 = Friends S6 held out, 7 = the films life+figures held out

For every target subject j a ridge map from the simultaneous responses of the other subjects (up to 3000 parcels) to the 1000 parcels of j.
Training runs are predicted CROSS-FITTED over groups of runs (season / remaining films): a run is never predicted by a map that saw it.
Validation runs are predicted by the map fitted on all training runs; they are used for diagnostics only and never enter any training.
Written to outputs/omni/arch/xsub/:
  xsub_f{F}_yx.npy     'split|run' -> {subject id: (n_s, 1000) float16}: cross-subject prediction of the training runs (raw target where unavailable)
  xsub_f{F}_yxval.npy  the same for the validation runs
  xsub_f{F}_stats.npy  rel (S, O): cross-fitted r between prediction and target on the training runs (a reliability estimate without repeats);
                       relv (S, O): the same on the validation runs;  k (S,): chosen log10 ridge strength;  has: 'split|run' -> (S,) bool;
                       noise_U (S, O, KMAX), noise_lam (S, KMAX), noise_sig2 (S,), res_sd (S, O): leading eigen-structure of the CORRELATION matrix of the
                       residual y - yx on the training runs (the part of a subject's signal that no other subject predicts: dominated by noise);
                       maps: (j, others) -> (W (1000 * n_others, 1000) float32, mu_x, mu_y) fitted on all training runs (for post-hoc mixing of predictions)
"""
import os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_tribe as T

fb = int(sys.argv[1])
KS, KMAX = (-1.0, 0.0, 0.5, 1.0, 1.5, 2.0), 64
OUTD = T.ROOT / 'project_3/outputs/omni/arch/xsub'
S, O, NT = len(T.SUBJECTS), T.N_OUT, T.N_TRIM
torch.set_grad_enabled(False)
t00 = time.time()

feats = T.load_features(['audio'])
data = T.Data(['audio'], feats, set(feats['audio']['train']))
keys = sorted(data.n)
val_keys = [k for k in keys if T.in_fold(k[0], fb)]
vset = set(val_keys)
train_keys = [k for k in keys if k not in vset]
grp = lambda k: T.block_of(k[0])
groups = sorted({grp(k) for k in train_keys})
print(f'fold {fb}: {len(train_keys)} training runs in groups {groups}, {len(val_keys)} validation runs ({time.time() - t00:.0f}s)', flush=True)


def aligned(k):
    ys = {j: data.y[k][s].double() for j, s in enumerate(T.SUBJECTS) if s in data.y[k]}
    return ys, min(len(v) for v in ys.values())


def block(sub, j):
    i = sub.index(j)
    return torch.arange(i * O, i * O + O)


# second moments per (set of subjects present, group of runs)
acc, classes = {}, {}
for k in train_keys:
    ys, n = aligned(k)
    pres = tuple(sorted(ys))
    classes[pres] = classes.get(pres, 0) + 1
    if len(pres) < 2:
        continue
    X = torch.cat([ys[j][NT:n - NT] for j in pres], 1)
    a = acc.setdefault((pres, grp(k)), [torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64), torch.zeros(X.shape[1], dtype=torch.float64), 0])
    a[0] += X.T @ X
    a[1] += X.sum(0)
    a[2] += len(X)
print(f'subject sets among the training runs: {classes} ({time.time() - t00:.0f}s)', flush=True)


def moments(sub, excl):
    m = O * len(sub)
    G, s, c = torch.zeros(m, m, dtype=torch.float64), torch.zeros(m, dtype=torch.float64), 0
    for (pres, g), (Gc, sc, cc) in acc.items():
        if g == excl or not set(sub) <= set(pres):
            continue
        idx = torch.cat([block(pres, j) for j in sub])
        G += Gc[idx][:, idx]
        s += sc[idx]
        c += cc
    return G, s, c


def fit(j, A, excl):
    sub = tuple(sorted(A + (j,)))
    G, s, c = moments(sub, excl)
    if c == 0:
        return None
    mu = s / c
    G = G - c * torch.outer(mu, mu)
    ix, iy = torch.cat([block(sub, a) for a in A]), block(sub, j)
    lam, Q = torch.linalg.eigh(G[ix][:, ix])
    lam = lam.clamp_min(0)
    lam_bar = float(lam.mean())
    QtC = Q.T @ G[ix][:, iy]
    return {kk: (Q @ (QtC / (lam + lam_bar * 10 ** kk)[:, None])).float() for kk in KS}, mu[ix].float(), mu[iy].float()


def pear_acc():
    return [torch.zeros(O, dtype=torch.float64) for _ in range(5)] + [0]


def pear_add(a, p, y):
    p, y = p.double(), y.double()
    a[0] += p.sum(0); a[1] += y.sum(0); a[2] += (p * p).sum(0); a[3] += (y * y).sum(0); a[4] += (p * y).sum(0); a[5] += len(p)


def pear_r(a):
    n = a[5]
    cov = a[4] - a[0] * a[1] / n
    return (cov / ((a[2] - a[0] ** 2 / n).clamp_min(1e-12).sqrt() * (a[3] - a[1] ** 2 / n).clamp_min(1e-12).sqrt())).float().numpy()


yx = {f'{k[0]}|{k[1]}': {s: data.y[k][s].cpu().numpy().astype(np.float16).copy() for s in data.y[k]} for k in train_keys}
yxv = {f'{k[0]}|{k[1]}': {s: data.y[k][s].cpu().numpy().astype(np.float16).copy() for s in data.y[k]} for k in val_keys}
has = {f'{k[0]}|{k[1]}': np.zeros(S, bool) for k in keys}
rel, relv, kbest, maps = np.zeros((S, O), np.float32), np.zeros((S, O), np.float32), np.zeros(S, np.float32), {}
nU, nlam, nsig2, res_sd = np.zeros((S, O, KMAX), np.float32), np.zeros((S, KMAX), np.float32), np.zeros(S, np.float32), np.ones((S, O), np.float32)

for j, sj in enumerate(T.SUBJECTS):
    t0 = time.time()
    pats = {}
    for k in keys:
        ys, n = aligned(k)
        if j in ys and len(ys) > 1:
            pats.setdefault(tuple(sorted(set(ys) - {j})), []).append(k)
    preds, predsv = {kk: {} for kk in KS}, {kk: {} for kk in KS}
    accs, accv = {kk: pear_acc() for kk in KS}, {kk: pear_acc() for kk in KS}
    full = {}
    for A, klist in pats.items():
        for g in groups + [None]:                               # None: fit on all training runs, predict the validation runs
            tk = [k for k in klist if (k in vset if g is None else (k not in vset and grp(k) == g))]
            if not tk and g is not None:
                continue
            f = fit(j, A, g)
            if f is None:
                continue
            Ws, mx, my = f
            if g is None:
                full[A] = f
            for k in tk:
                ys, n = aligned(k)
                X = torch.cat([ys[a][:n] for a in A], 1).float() - mx
                for kk in KS:
                    p = X @ Ws[kk] + my
                    (predsv if g is None else preds)[kk][k] = p.half()
                    pear_add((accv if g is None else accs)[kk], p[NT:n - NT], ys[j][NT:n - NT])
    rs = {kk: pear_r(accs[kk]) for kk in KS}
    kb = max(KS, key=lambda kk: float(rs[kk].mean()))
    kbest[j], rel[j] = kb, rs[kb]
    relv[j] = pear_r(accv[kb]) if accv[kb][5] else 0
    for A, f in full.items():
        maps[(j, A)] = (f[0][kb].numpy(), f[1].numpy(), f[2].numpy())
    # residual structure on the training runs
    C, sm, cnt = torch.zeros(O, O, dtype=torch.float64), torch.zeros(O, dtype=torch.float64), 0
    for k, p in preds[kb].items():
        ys, n = aligned(k)
        name = f'{k[0]}|{k[1]}'
        yx[name][sj][:n] = p.numpy()
        has[name][j] = True
        e = (ys[j][:n] - p.double())[NT:n - NT]
        C += e.T @ e; sm += e.sum(0); cnt += len(e)
    for k, p in predsv[kb].items():
        ys, n = aligned(k)
        name = f'{k[0]}|{k[1]}'
        yxv[name][sj][:n] = p.numpy()
        has[name][j] = True
    C = C / cnt - torch.outer(sm / cnt, sm / cnt)
    sd = C.diagonal().clamp_min(1e-8).sqrt()
    R = C / torch.outer(sd, sd)
    lam, U = torch.linalg.eigh(R)
    lam, U = lam.flip(0), U.flip(1)
    nU[j], nlam[j], nsig2[j], res_sd[j] = U[:, :KMAX].float().numpy(), lam[:KMAX].float().numpy(), float(lam[KMAX:].mean()), sd.float().numpy()
    print(f'sub-0{sj}: patterns { {A: len(v) for A, v in pats.items()} } | ridge k {kb} (cross-fitted mean r by k: { {kk: round(float(rs[kk].mean()), 4) for kk in KS} }) | '
          f'cross-subject r: training runs {rel[j].mean():.4f}, validation runs {relv[j].mean():.4f} | residual correlation eigenvalues {np.round(nlam[j][:8], 1).tolist()} ... '
          f'top 10 / 20 / 50 hold {lam[:10].sum() / O:.3f} / {lam[:20].sum() / O:.3f} / {lam[:50].sum() / O:.3f} of the variance, bulk mean {nsig2[j]:.3f} ({time.time() - t0:.0f}s)', flush=True)

np.save(OUTD / f'xsub_f{fb}_yx.npy', yx)
np.save(OUTD / f'xsub_f{fb}_yxval.npy', yxv)
np.save(OUTD / f'xsub_f{fb}_stats.npy', dict(rel=rel, relv=relv, k=kbest, has=has, noise_U=nU, noise_lam=nlam, noise_sig2=nsig2, res_sd=res_sd, maps=maps, subjects=T.SUBJECTS))
print(f'cross-subject r over subjects: training (cross-fitted) {rel.mean():.4f}, validation {relv.mean():.4f}; quantiles of rel {np.round(np.quantile(rel, [0.05, 0.25, 0.5, 0.75, 0.95]), 3).tolist()}')
print(f'XSUB_DONE ({time.time() - t00:.0f}s)', flush=True)
