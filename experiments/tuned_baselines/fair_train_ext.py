# -*- coding: utf-8 -*-
"""fair_train_ext.py (2026-11-30): q18, the exploratory extension of q16 (README note written before the first output): learning-rate grids one step wider on both sides,
epoch grid with 0 (the untrained network) and, for Perturb-seq, 600; everything else is fair_train.py.  Original docstring follows.

fair_train.py (2026-11-30): q16, the fair-baseline experiment on CNeuroMod-THINGS and Perturb-seq (pre-specification log and its amendment, both written before the first output).

One job = one cell (dataset, source, unit, outer fold).  All arms, seeds and learning rates of a cell are trained together as independent networks in one batched model: every network has its
own parameters and its own AdamW state (the update is that of torch.optim.AdamW, weight decay 0.05, with the learning rate of that network); networks with the same seed share the initial
weights, the batch order and the dropout masks.  Data preparation, bases, metric matrices and the network architecture are those of things_train_nfrac.py / perturb_train_nfrac.py (imported).
Only difference in the batching: a last batch of fewer than 32 rows is merged into the previous one (the correlation losses are ill-defined on tiny batches); this applies to all arms.

arms      mse | corr (1 - Pearson r over the batch, averaged over outputs) | corrmse (corr + 0.03 MSE) | msecorr (MSE + corr) | pwK | snrK, plus 'ridge' (linear ridge from the features, no network)
readouts  closed-form ridge from the 1024-d hidden layer to all outputs, lambda in 1e1..1e11 and the limit lambda -> infinity (W proportional to H'Y, written as lambda = inf with the scale of 1e11);
          'per' = one lambda per output (primary), 'shared' = one lambda for all outputs; both chosen on the inner-validation fold
selection per arm and readout: the learning rate of the cell = highest mean over seeds of the best inner-validation score; epochs and lambda per seed at that learning rate
recal     for every arm, seed and readout: one positive gain per variance-rank band of the training-target principal components (ranks 1-5, 6-20, 21-64, 65-128, 129-256, rest), fitted on the
          inner-validation predictions to maximise the mean per-output r, applied to the test predictions (basis of the corresponding training rows in each phase)
output    one npz per cell: per arm and readout (plain and _recal) the cluster-bootstrap vectors of the test score (same draws as nfrac_analyze.py, draw 0 = point estimate), the inner scores, the
          chosen learning rate / epoch / lambda, the inner-score curves, and the test predictions of the 'per' readout (float16)
usage     python3 -I fair_train.py --dataset things|perturb --source S --unit U --fold F --out DIR [--smoke]
          python3 -I fair_train.py --selftest        (checks the batched update, the readout and the claim that a rotated full-width head equals a K-output head)
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np                                    # noqa: E402
import things_train_nfrac as TT                       # noqa: E402  (imports scipy before torch)
import perturb_train_nfrac as PT                      # noqa: E402
import torch                                          # noqa: E402
import torch.nn.functional as F                       # noqa: E402
import nfrac_analyze as NA                            # noqa: E402

P0 = '${PROJECT}'
LRS = {'clipL': [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3], 'dinov2L': [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4], 'esm2': [3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2], 'genept': [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3]}
EPOCHS = [1, 2, 4, 6, 8, 10, 15, 20, 30, 40, 60, 80, 100, 150, 200, 300, 400]
LAMS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11]      # index len(LAMS) = the limit lambda -> infinity
ARMS = {'things': ['mse', 'corr', 'corrmse', 'msecorr', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'snr32', 'snr128'],
        'perturb': ['mse', 'corr', 'corrmse', 'msecorr', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'snr32']}
BANDS = [(0, 5), (5, 20), (20, 64), (64, 128), (128, 256)]
CORR_MSE_W = {'corr': (1.0, 0.0), 'corrmse': (1.0, 0.03), 'msecorr': (1.0, 1.0), 'mse': (0.0, 1.0)}   # (weight of corr loss, weight of MSE)
HID, BS, WD, DROP = 1024, 256, 0.05, 0.1
READ = ['per', 'shared']


def log(m):
    print(time.strftime('%H:%M:%S') + ' ' + m, flush=True)


# ---------------------------------------------------------------- data
def load_cell(dataset, source, unit, f):
    """returns (prep(mask) -> (X, Y, bases), masks dict, metric function)"""
    if dataset == 'things':
        common, Yall, concepts, fold = TT.load_parc(P0 + '/external_data/things_parc', 'concept')
        fz = np.load(P0 + '/external_data/things_feat/%s.npz' % source)
        fx = {n: i for i, n in enumerate(fz['names'].tolist())}
        Xf = fz['X'][[fx[n] for n in common]].astype(np.float64)
        others = [s for s in TT.SUBS if s != unit]

        def prep(m):
            def z(A):
                sd = A[m].std(0)
                return (A - A[m].mean(0)) / np.where(sd > 1e-6 * np.median(sd), sd + 1e-8, 1.0)
            Yt = z(Yall[unit])
            Xo = np.concatenate([z(Yall[o]) for o in others], axis=1)
            B = TT.build_bases(Yt[m], Xo[m], concepts[m], 100 + f, [256])
            return z(Xf), Yt, B
        metric = TT.arm_metric
    else:
        pdir = P0 + '/external_data/perturb4/prep'
        cluster_of, fold_of = PT.load_universe(pdir)
        ids, Yall = PT.load_line(pdir, unit)
        others = {o: PT.load_line(pdir, o) for o in PT.LINES if o != unit}
        fz = np.load('%s/feat_%s.npz' % (pdir, source))
        fx = {g: i for i, g in enumerate(fz['ids'].tolist())}
        Xf = fz['X'][[fx[g] for g in ids]].astype(np.float64)
        fold = np.array([fold_of[g] for g in ids])
        clus = np.array([cluster_of[g] for g in ids])

        def prep(m):
            Yt, X = PT.standardise_like(Yall, m), PT.standardise_like(Xf, m)
            C, cnt = PT.consensus(ids, others, fold_of, set(fold[m].tolist()))
            has = m & (cnt > 0)
            B = PT.build_bases(Yt[m], has[m], C[has], clus[has], 100 + f, [PT.PDEF])
            return X, Yt, B
        metric = PT.arm_metric
    assert np.isfinite(Xf).all()
    te = fold == f
    iv = fold == (f + 1) % 5
    return prep, dict(te=te, iv=iv, full=~te, inner=~te & ~iv), metric


# ---------------------------------------------------------------- batched networks
class Batched:
    """M independent copies of Net(d, q): LayerNorm - Linear(d, HID) - GELU - Dropout - Linear(HID, q)"""

    def __init__(self, d, q, seed_of, lr, dev, init=None):
        M = len(seed_of)
        base = {}
        for s in sorted(set(seed_of)):
            torch.manual_seed(s)
            n = TT.Net(d, q)
            base[s] = [n.ln.weight, n.ln.bias, n.fc1.weight, n.fc1.bias, n.fc2.weight, n.fc2.bias]
        if init is not None:
            base = init
        self.p = [torch.stack([base[s][i].detach() for s in seed_of]).to(dev).requires_grad_(True) for i in range(6)]
        self.m = [torch.zeros_like(p) for p in self.p]
        self.v = [torch.zeros_like(p) for p in self.p]
        self.t = 0
        self.lr = torch.tensor(lr, dtype=torch.float32, device=dev)
        self.useeds = sorted(set(seed_of))
        self.sidx = torch.tensor([self.useeds.index(s) for s in seed_of], device=dev)
        self.M, self.d, self.q, self.dev = M, d, q, dev

    def forward(self, xn, drop):
        """xn [S, B, d]: batch of every seed, layer-normalised without affine; drop [S, B, HID] or None"""
        lnw, lnb, w1, b1, w2, b2 = self.p
        x = xn[self.sidx] * lnw[:, None, :] + lnb[:, None, :]
        h = F.gelu(torch.baddbmm(b1[:, None, :], x, w1.transpose(1, 2)))
        if drop is not None:
            h = h * drop[self.sidx]
        return torch.baddbmm(b2[:, None, :], h, w2.transpose(1, 2))

    @torch.no_grad()
    def hidden(self, m, X_ln):
        lnw, lnb, w1, b1 = self.p[0][m], self.p[1][m], self.p[2][m], self.p[3][m]
        return F.gelu((X_ln * lnw + lnb) @ w1.T + b1)

    @torch.no_grad()
    def step(self, grads):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1, c2 = 1 - b1 ** self.t, math.sqrt(1 - b2 ** self.t)
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            lr = self.lr.view((self.M,) + (1,) * (p.dim() - 1))
            p.mul_(1 - lr * WD)
            m.mul_(b1).add_(g, alpha=1 - b1)
            v.mul_(b2).addcmul_(g, g, value=1 - b2)
            p.sub_((lr / c1) * (m / (v.sqrt() / c2).add_(eps)))


class Losses:
    """sum over networks of the arm's loss (networks do not share parameters, so each gets the gradient of its own loss)"""

    def __init__(self, arm_of, metrics, q, dev):
        self.plain = [i for i, a in enumerate(arm_of) if a in CORR_MSE_W]
        self.metric = [i for i, a in enumerate(arm_of) if a not in CORR_MSE_W]
        self.wc = torch.tensor([CORR_MSE_W[arm_of[i]][0] for i in self.plain], device=dev)
        self.use_corr = any(CORR_MSE_W[arm_of[i]][0] > 0 for i in self.plain)
        self.wm = torch.tensor([CORR_MSE_W[arm_of[i]][1] for i in self.plain], device=dev)
        if self.metric:
            Ks = [metrics[arm_of[i]].shape[1] for i in self.metric]
            V = torch.zeros(len(self.metric), q, max(Ks), device=dev)
            for j, i in enumerate(self.metric):
                V[j, :, :Ks[j]] = torch.tensor(metrics[arm_of[i]], dtype=torch.float32, device=dev)
            self.V, self.K = V, torch.tensor(Ks, dtype=torch.float32, device=dev)

    def __call__(self, out, y):
        total = 0.0
        if self.plain:
            o, t = out[self.plain], y[self.plain]
            mse = ((t - o) ** 2).mean((1, 2))
            loss = self.wm * mse
            if self.use_corr:
                oc, tc = o - o.mean(1, keepdim=True), t - t.mean(1, keepdim=True)
                r = (oc * tc).sum(1) / ((oc ** 2).sum(1) + 1e-6).sqrt() / ((tc ** 2).sum(1) + 1e-6).sqrt()
                loss = loss + self.wc * (1 - r).mean(1)
            total = total + loss.sum()
        if self.metric:
            e = torch.bmm(y[self.metric] - out[self.metric], self.V)
            total = total + ((e ** 2).sum((1, 2)) / (e.shape[1] * self.K)).sum()
        return total


def batches(n):
    s = list(range(0, n, BS))
    if len(s) > 1 and n - s[-1] < 32:
        s.pop()
    return [(a, s[i + 1] if i + 1 < len(s) else n) for i, a in enumerate(s)]


def train(net, losses, X_ln, Y, max_ep, seeds_used, on_epoch, dropout=True):
    n = X_ln.shape[0]
    gens = {s: torch.Generator(device=net.dev).manual_seed(1000 + s) for s in seeds_used}
    for ep in range(1, max_ep + 1):
        perms = torch.stack([torch.randperm(n, generator=gens[s], device=net.dev) for s in net.useeds])
        for a, b in batches(n):
            idx = perms[:, a:b]
            xb, yb = X_ln[idx], Y[idx]                                    # [S, B, d], [S, B, q]
            drop = None
            if dropout:
                drop = torch.stack([(torch.rand(b - a, HID, generator=gens[s], device=net.dev) >= DROP).float() / (1 - DROP) for s in net.useeds])
            out = net.forward(xb, drop)
            loss = losses(out, yb[net.sidx])
            grads = torch.autograd.grad(loss, net.p)
            net.step(grads)
        on_epoch(ep)


# ---------------------------------------------------------------- readout, scores, recalibration
@torch.no_grad()
def ridge_all(Htr, Ytr, Hev):
    """predictions [len(LAMS)+1, n_ev, q] of the ridge readout for every lambda and for the limit lambda -> inf (scaled as 1e11)"""
    mh, my = Htr.mean(0), Ytr.mean(0)
    A, Yc, E = Htr - mh, Ytr - my, Hev - mh
    n, h = A.shape
    primal = n >= h
    G = A.T @ A if primal else A @ A.T
    R = A.T @ Yc if primal else Yc
    L_ = E if primal else E @ A.T
    I = torch.eye(G.shape[0], device=G.device)
    out = torch.empty(len(LAMS) + 1, E.shape[0], Ytr.shape[1], device=G.device)
    lam_t = torch.tensor(LAMS, dtype=G.dtype, device=G.device)
    C, info = torch.linalg.cholesky_ex(G.unsqueeze(0) + lam_t[:, None, None] * I)
    bad = set(torch.nonzero(info).flatten().tolist())
    w = Q = None
    for i, lam in enumerate(LAMS):
        if i not in bad:
            sol = torch.cholesky_solve(R, C[i])
        else:                                                              # not positive definite in float32: eigen-decomposition
            if w is None:
                w, Q = torch.linalg.eigh(G)
            sol = Q @ ((Q.T @ R) / (w.clamp_min(0) + lam).unsqueeze(1))
        out[i] = L_ @ sol + my
    out[len(LAMS)] = (E @ (A.T @ Yc)) / LAMS[-1] + my
    return out


@torch.no_grad()
def col_r(P, Y):
    """P [..., n, q], Y [n, q] -> r [..., q]"""
    P = P - P.mean(-2, keepdim=True)
    Y = Y - Y.mean(0)
    return (P * Y).sum(-2) / ((P * P).sum(-2) * (Y * Y).sum(0)).sqrt().clamp_min(1e-12)


@torch.no_grad()
def select(preds, Yev):
    """inner-validation selection of lambda; returns {'per': (score, lam idx [q], preds [n, q]), 'shared': (score, lam idx, preds)}"""
    r = col_r(preds, Yev)                                                  # [L, q]
    best, idx = r.max(0)
    comp = torch.gather(preds, 0, idx[None, None, :].expand(1, preds.shape[1], preds.shape[2]))[0]
    mean = r.mean(1)
    j = int(mean.argmax())
    return dict(per=(float(best.mean()), idx, comp), shared=(float(mean[j]), j, preds[j]))


def pick(preds, lam):
    if isinstance(lam, int):
        return preds[lam]
    return torch.gather(preds, 0, lam[None, None, :].expand(1, preds.shape[1], preds.shape[2]))[0]


@torch.no_grad()
def band_components(P, U):
    comps, rem = [], P
    for a, b in BANDS:
        Ub = U[:, a:min(b, U.shape[1])]
        C = (P @ Ub) @ Ub.T
        comps.append(C)
        rem = rem - C
    comps.append(rem)
    return comps


def fit_gains(Piv, Yiv, U, iters=400, lr=0.05):
    """positive gain per rank band maximising the mean per-output r on the inner-validation predictions; returns (gains [6], r before, r after)"""
    with torch.no_grad():
        C = torch.stack(band_components(Piv - Piv.mean(0), U))              # [6, n, q]
        energy = (C ** 2).sum((1, 2))
        C = C * (energy > 1e-8 * energy.sum())[:, None, None]               # an (almost) empty band keeps gain 1 instead of amplifying round-off
        yc = Yiv - Yiv.mean(0)
        c = torch.einsum('bnq,nq->qb', C, yc)
        M = torch.stack([torch.einsum('bnq,nq->qb', C, C[a]) for a in range(C.shape[0])], 2)     # [q, 6, 6]
        yn = (yc ** 2).sum(0).sqrt().clamp_min(1e-12)

    def score(g):
        den = torch.einsum('qba,b,a->q', M, g, g).clamp_min(1e-20).sqrt()
        return ((c @ g) / (den * yn)).mean()
    th = torch.zeros(C.shape[0], device=Piv.device, requires_grad=True)
    opt = torch.optim.Adam([th], lr=lr)
    with torch.no_grad():
        before = float(score(torch.ones_like(th)))
    best, bg = before, torch.ones_like(th)
    for _ in range(iters):
        s = score(th.exp())
        opt.zero_grad()
        (-s).backward()
        opt.step()
        with torch.no_grad():
            v = float(score(th.exp()))
            if v > best:
                best, bg = v, th.exp().clone()
    return bg, before, best


@torch.no_grad()
def apply_gains(P, U, g):
    return sum(gi * C for gi, C in zip(g, band_components(P, U)))


# ---------------------------------------------------------------- one cell
def run_cell(a):
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    log('device=%s torch=%s' % (dev, torch.__version__))
    ds, src, unit, f = a.dataset, a.source, a.unit, a.fold
    arms, lrs, epochs, seeds, reps = ARMS[ds], LRS[src], [0] + EPOCHS + ([600] if ds == 'perturb' else []), [0, 1, 2], 10000
    if a.smoke:
        lrs, epochs, reps = lrs[1:3], [0, 1, 2], 200
    os.makedirs(a.out, exist_ok=True)
    out_path = '%s/%s_%s_%s_f%d.npz' % (a.out, ds, src, unit, f)
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = json.dumps(dict(ds=ds, src=src, unit=unit, fold=f, arms=arms, lrs=lrs, epochs=epochs, seeds=seeds, lams=LAMS, reps=reps, smoke=a.smoke,
                          code=[hashlib.sha256(open('%s/%s' % (here, n), 'rb').read()).hexdigest()[:12] for n in
                                ('fair_train_ext.py', 'things_train_nfrac.py', 'perturb_train_nfrac.py', 'nfrac_analyze.py')]), sort_keys=True)
    if os.path.exists(out_path):
        try:
            if np.load(out_path)['cfg'].item() == cfg:
                log('ALL_OUTPUTS_PRESENT %s' % out_path)
                return
        except Exception:                                                  # torn or old-format file
            pass
    t0 = time.time()
    prep, masks, metric = load_cell(ds, src, unit, f)
    T = lambda A: torch.tensor(A, dtype=torch.float32, device=dev)
    phase = {}
    for name in ('inner', 'full'):
        X, Y, B = prep(masks[name])
        d, q = X.shape[1], Y.shape[1]
        ev = masks['iv'] if name == 'inner' else masks['te']
        Xtr, Xev = T(X[masks[name]]), T(X[ev])
        phase[name] = dict(Xtr=Xtr, Xev=Xev, Ltr=F.layer_norm(Xtr, (d,)), Lev=F.layer_norm(Xev, (d,)), Y=T(Y[masks[name]]), Yev=T(Y[ev]),
                           U=T(B['pca_U'][:, :BANDS[-1][1]]), metrics={m: metric(m, B)[0] for m in arms if m not in CORR_MSE_W})
    I_, F_ = phase['inner'], phase['full']
    log('bases built (%.0fs): %d features, %d outputs, train/inner-val/test = %d/%d/%d' % (
        time.time() - t0, d, q, I_['Y'].shape[0], I_['Yev'].shape[0], F_['Yev'].shape[0]))

    # ------------ ridge from the features
    res = {}
    sel = select(ridge_all(I_['Xtr'], I_['Y'], I_['Xev']), I_['Yev'])
    final = ridge_all(F_['Xtr'], F_['Y'], F_['Xev'])
    for rd in READ:
        score, lam, piv = sel[rd]
        g, before, after = fit_gains(piv, I_['Yev'], I_['U'])
        pt = pick(final, lam)
        res[('ridge', 0, rd)] = dict(inner=score, inner_recal=after, lr=float('nan'), epoch=0, lam=lam, gains=g, pred=pt, pred_recal=apply_gains(pt, F_['U'], g))

    # ------------ networks: inner phase
    grid = [(m, lr, s) for m in arms for lr in lrs for s in seeds]
    net = Batched(d, q, [s for _, _, s in grid], [lr for _, lr, _ in grid], dev)
    losses = Losses([m for m, _, _ in grid], I_['metrics'], q, dev)
    curve = {rd: np.full((len(grid), len(epochs)), -np.inf) for rd in READ}
    best = {rd: [None] * len(grid) for rd in READ}

    def inner_eval(ep):
        if ep not in epochs:
            return
        ei = epochs.index(ep)
        for i in range(len(grid)):
            sel = select(ridge_all(net.hidden(i, I_['Ltr']), I_['Y'], net.hidden(i, I_['Lev'])), I_['Yev'])
            for rd in READ:
                score, lam, piv = sel[rd]
                curve[rd][i, ei] = score
                if best[rd][i] is None or score > best[rd][i][0]:
                    best[rd][i] = (score, ep, lam, piv.cpu())
        if ei % 4 == 0 or ei == len(epochs) - 1:
            log('  inner epoch %d evaluated (%.0fs)' % (ep, time.time() - t0))
    inner_eval(0)
    train(net, losses, I_['Ltr'], I_['Y'], max(epochs), seeds, inner_eval)
    del net, losses
    torch.cuda.empty_cache()

    # ------------ choose learning rate per arm and readout, epoch and lambda per seed
    chosen = {}
    for m in arms:
        for rd in READ:
            by_lr = [np.mean([best[rd][grid.index((m, lr, s))][0] for s in seeds]) for lr in lrs]
            lr = lrs[int(np.argmax(by_lr))]
            for s in seeds:
                score, ep, lam, piv = best[rd][grid.index((m, lr, s))]
                g, before, after = fit_gains(piv.to(dev), I_['Yev'], I_['U'])
                chosen[(m, s, rd)] = dict(inner=score, inner_recal=after, lr=lr, epoch=ep, lam=lam, gains=g)

    # ------------ final phase
    fgrid = sorted(set((m, v['lr'], s) for (m, s, rd), v in chosen.items()))
    net = Batched(d, q, [s for _, _, s in fgrid], [lr for _, lr, _ in fgrid], dev)
    losses = Losses([m for m, _, _ in fgrid], F_['metrics'], q, dev)
    need = {}
    for (m, s, rd), v in chosen.items():
        need.setdefault(v['epoch'], []).append((fgrid.index((m, v['lr'], s)), m, s, rd))

    def final_eval(ep):
        cache = {}
        for i, m, s, rd in need.get(ep, []):
            if i not in cache:
                cache[i] = ridge_all(net.hidden(i, F_['Ltr']), F_['Y'], net.hidden(i, F_['Lev']))
            c = chosen[(m, s, rd)]
            pt = pick(cache[i], c['lam'])
            res[(m, s, rd)] = dict(c, pred=pt, pred_recal=apply_gains(pt, F_['U'], c['gains']))
    final_eval(0)
    train(net, losses, F_['Ltr'], F_['Y'], max(need), seeds, final_eval)
    del net, losses
    torch.cuda.empty_cache()
    log('final phase done (%.0fs)' % (time.time() - t0))

    # ------------ scores with the cluster bootstrap and output
    CW, Yraw, C = (NA.things_setup if ds == 'things' else NA.perturb_setup)(reps, 0)[:3]
    te_idx = np.where(masks['te'])[0]
    scorer = NA.Scorer(Yraw[unit][te_idx], CW[:, C[unit][te_idx]])
    store = dict(cfg=np.array(cfg), test_idx=te_idx, arms=np.array(arms + ['ridge']), lrs=np.array(lrs), epochs=np.array(epochs), lams=np.array(LAMS))
    for m in arms + ['ridge']:
        ss = [0] if m == 'ridge' else seeds
        for rd in READ:
            for suf in ('', '_recal'):
                B_ = np.stack([scorer.mean_r(res[(m, s, rd)]['pred' + suf].double().cpu().numpy()) for s in ss])
                assert np.isfinite(B_).all(), 'non-finite score %s %s' % (m, rd)
                store['boot_%s_%s%s' % (m, rd, suf)] = B_.astype(np.float32)
            store['inner_%s_%s' % (m, rd)] = np.array([res[(m, s, rd)]['inner'] for s in ss])
            store['inner_%s_%s_recal' % (m, rd)] = np.array([res[(m, s, rd)]['inner_recal'] for s in ss])
            store['lr_%s_%s' % (m, rd)] = np.array([res[(m, s, rd)]['lr'] for s in ss])
            store['epoch_%s_%s' % (m, rd)] = np.array([res[(m, s, rd)]['epoch'] for s in ss])
            lam = [res[(m, s, rd)]['lam'] for s in ss]
            store['lam_%s_%s' % (m, rd)] = np.array(lam) if rd == 'shared' else np.stack([np.bincount(x.cpu().numpy(), minlength=len(LAMS) + 1) for x in lam])
            store['gains_%s_%s' % (m, rd)] = np.stack([res[(m, s, rd)]['gains'].cpu().numpy() for s in ss])
            if m != 'ridge':
                store['curve_%s_%s' % (m, rd)] = np.stack([[curve[rd][grid.index((m, lr, s))] for s in seeds] for lr in lrs])
        store['pred_%s' % m] = np.stack([res[(m, s, 'per')]['pred'].cpu().numpy() for s in ss]).astype(np.float16)
    tmp = '%s.tmp%d.npz' % (out_path[:-4], os.getpid())
    np.savez_compressed(tmp, **store)
    os.replace(tmp, out_path)
    for m in arms + ['ridge']:
        log('  %-8s per: test %.4f recal %.4f inner %.4f | shared: test %.4f | lr %s epoch %s' % (
            m, store['boot_%s_per' % m][:, 0].mean(), store['boot_%s_per_recal' % m][:, 0].mean(), store['inner_%s_per' % m].mean(),
            store['boot_%s_shared' % m][:, 0].mean(), sorted(set(store['lr_%s_per' % m].tolist())), store['epoch_%s_per' % m].tolist()))
    log('FAIR_DONE %s %s %s f%d (%.0fs)' % (ds, src, unit, f, time.time() - t0))


# ---------------------------------------------------------------- self test
def selftest():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(7)
    n, d, q, K = 600, 40, 70, 8
    X = torch.randn(n, d, device=dev)
    Y = X @ torch.randn(d, q, device=dev) / 6 + torch.randn(n, q, device=dev)
    ev, U = torch.linalg.eigh(torch.cov(Y.T))
    ev, U = ev.flip(0), U.flip(1)
    V = (U[:, :K] / ev[:K].sqrt()).cpu().numpy()
    Xl = F.layer_norm(X, (d,))
    # 1. batched update == torch.optim.AdamW on Net (no dropout, same batches), for an MSE network and a metric network with different learning rates
    arm_of, lrs = ['mse', 'pwK'], [1e-3, 3e-4]
    net = Batched(d, q, [0, 0], lrs, dev)
    losses = Losses(arm_of, {'pwK': V}, q, dev)
    refs = []
    for arm, lr in zip(arm_of, lrs):
        torch.manual_seed(0)
        r = TT.Net(d, q).to(dev)
        refs.append((r, torch.optim.AdamW(r.parameters(), lr=lr, weight_decay=WD), arm))
    for step in range(30):
        idx = torch.randperm(n, device=dev)[:128]
        out = net.forward(Xl[idx][None], None)
        loss = losses(out, Y[idx][None][net.sidx])
        net.step(torch.autograd.grad(loss, net.p))
        for r, opt, arm in refs:
            err = Y[idx] - r.fc2(r.hidden(X[idx]))
            l = (err ** 2).mean() if arm == 'mse' else ((err @ torch.tensor(V, device=dev)) ** 2).mean()
            opt.zero_grad()
            l.backward()
            opt.step()
    for i, (r, _, arm) in enumerate(refs):
        h_ref, h_bat = r.hidden(X).detach(), net.hidden(i, Xl)
        dlt = float((h_ref - h_bat).abs().max())
        print('selftest 1 %-4s hidden layer max abs difference %.2e (scale %.2f)' % (arm, dlt, float(h_ref.abs().max())))
        assert dlt < 2e-3
    # 2. readout == TT.refit on the shared grid points
    H = net.hidden(0, Xl)
    a_ = ridge_all(H[:400], Y[:400], H[400:])
    b_, = TT.refit(H[:400], Y[:400], [H[400:]])
    for j, lam in enumerate(TT.LAMS_R):
        k = LAMS.index(lam)
        dr = float((col_r(a_[k], Y[400:]) - col_r(b_[j], Y[400:])).abs().max())
        assert dr < 2e-3, (lam, dr)
    print('selftest 2 readout agrees with things_train_nfrac.refit for lambda', TT.LAMS_R)
    # 3. rotated full-width head (y = U sqrt(L) z, loss on the first K whitened coordinates) == K-output head fitted to those coordinates
    Z = (Y @ torch.tensor(V, device=dev))
    torch.manual_seed(3)
    full, small = TT.Net(d, q).to(dev), TT.Net(d, K).to(dev)
    with torch.no_grad():
        for p_s, p_f in zip(list(small.ln.parameters()) + list(small.fc1.parameters()), list(full.ln.parameters()) + list(full.fc1.parameters())):
            p_s.copy_(p_f)
        small.fc2.weight.copy_(full.fc2.weight[:K])
        small.fc2.bias.copy_(full.fc2.bias[:K])
    opts = [torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=WD) for m in (full, small)]
    for step in range(30):
        idx = torch.randperm(n, device=dev)[:128]
        for m, opt in zip((full, small), opts):
            z = m.fc2(m.hidden(X[idx]))[:, :K]
            opt.zero_grad()
            ((Z[idx] - z) ** 2).mean().backward()
            opt.step()
    dlt = float((full.hidden(X) - small.hidden(X)).abs().max())
    print('selftest 3 rotated full-width head vs K-output head: hidden layer max abs difference %.2e' % dlt)
    assert dlt < 1e-5
    # 4. recalibration never lowers the inner score, and gain 1 reproduces the input
    g, before, after = fit_gains(a_[3], Y[400:], U[:, :256])
    assert after >= before - 1e-9
    assert float((apply_gains(a_[3], U, torch.ones(6, device=dev)) - a_[3]).abs().max()) < 1e-3
    print('selftest 4 recalibration: inner r %.4f -> %.4f, gains %s' % (before, after, [round(float(x), 3) for x in g]))
    print('SELFTEST_PASSED')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', choices=['things', 'perturb'])
    ap.add_argument('--source')
    ap.add_argument('--unit')
    ap.add_argument('--fold', type=int)
    ap.add_argument('--out')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    assert a.dataset and a.source and a.unit and a.fold is not None and a.out
    run_cell(a)


if __name__ == '__main__':
    main()
