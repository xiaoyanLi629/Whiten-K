#!/usr/bin/env python
"""ridge_stim.py (2026-11-30, pre-specified q19): closed-form linear ridge from the stimulus features of the stage-2 trunk to the 1000 parcels of each subject.

    python scripts/omni/ridge_stim.py --fold 5 --configs full_A,p256_B [--double] [--tag x]
    python scripts/omni/ridge_stim.py --fold 5 --configs p256_C --banded 30
    python scripts/omni/ridge_stim.py --fold 5 --selftest

Features, per-split centring, standardisation and the train / held-out split are those of the trunk (train_tribe.Data with split_center, statistics over all labelled
splits).  A design row holds the features of the delayed TRs t - d, d in the delay set of the configuration (negative d = later stimulus), after an optional PCA of
every feature stream (fitted on training rows).  Every run is trimmed by 5 TRs at both ends.  One strength per subject and parcel: the mean eigenvalue of the centred
Gram matrix times 10**k, k in KS, chosen by the mean over three inner folds (training clusters, stratified) of the correlation on the inner held-out rows; the final
model is fitted on all training rows.  Held-out responses are read only for scoring.
Output: outputs/omni/ridge/<config>[_banded][_tag]_f<fold>.json and outputs/omni/ridge/preds/<same>.npy ({'split|run': (n, 4, 1000)})."""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ['TRIBE_DEVICE'] = 'cpu'
os.environ.setdefault('TRIBE_THREADS', '8')
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_tribe as T      # noqa: E402
import pe_battery as PB      # noqa: E402

OUT = T.OUT.parent / 'omni' / 'ridge'
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SRC = {5: 'omni30ft', 7: 'omni30fhm', 2: 'omni30ff2a', 8: 'omni30fbw'}
FROZEN = ['llama', 'llama_w2048_pca512', 'w2vbert', 'whisper_l3_pca256', 'vjepa', 'clip_l_pca512']
HOLD = {7: ('life', 'figures'), 8: ('bourne', 'wolf')}
TRIM, NO, SUBS = T.N_TRIM, T.N_OUT, list(T.SUBJECTS)
NS = len(SUBS)
KS = [float(k) for k in np.arange(-2.0, 3.01, 0.5)]
NG = 3
rng_ = lambda a, b: list(range(a, b + 1))
CONFIGS = {'full_A': (None, [3]), 'full_B': (None, rng_(2, 6)), 'p256_B': (256, rng_(2, 6)), 'p256_C': (256, rng_(1, 10)), 'p256_D': (256, rng_(-2, 11)),
           'p256_E': (256, rng_(-5, 14)), 'p128_C': (128, rng_(1, 10)), 'p128_E': (128, rng_(-5, 14)), 'p64_E': (64, rng_(-5, 14)), 'p512_C': (512, rng_(1, 10)),
           'p256_F': (256, list(range(-10, 19, 2))), 'p128_F': (128, rng_(-10, 19)), 'p512_F': (512, list(range(-5, 14, 2))), 'full_F': (None, list(range(-4, 12, 3))),
           'selftest': (16, [3, 4])}
T0 = time.time()


def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


def held(split, fold):
    if fold in HOLD:
        return T.block_of(split) == 6 and re.sub(r'\d+$', '', split) in HOLD[fold]
    return T.block_of(split) == fold


def cluster_of(split):
    return split[:-1] if re.match(r's\d\de\d\d[a-d]$', split) else split


def stratum_of(split):
    return split[:3] if re.match(r's\d\de\d\d[a-d]$', split) else re.sub(r'\d+$', '', split)


def kstr(k):
    return f'{k[0]}|{k[1]}'


class Prep:
    def __init__(self, fold):
        self.fold = fold
        self.names = FROZEN + [f'{SRC[fold]}_video_l5', f'{SRC[fold]}_audio_l5']
        self.feats = T.load_features(self.names)
        train_all = set(self.feats[self.names[0]]['train'])
        self.data = T.Data(self.names, self.feats, train_all, split_center=True)
        keys = sorted(self.data.n)
        self.val = [k for k in keys if held(k[0], fold)]
        self.train = [k for k in keys if not held(k[0], fold)]
        assert not set(self.val) & set(self.train)
        tgt = PB.load_dict(PB.REFS / f'targets_f{fold}.npy')
        assert set(map(kstr, self.val)) == set(tgt), (len(self.val), len(tgt))
        for k in keys:
            ls = {len(v) for v in self.data.y[k].values()}
            assert ls == {self.data.n[k]}, (k, ls, self.data.n[k])
        strata = {}
        for k in self.train:
            strata.setdefault(stratum_of(k[0]), set()).add(cluster_of(k[0]))
        gof, c = {}, 0
        for st in sorted(strata):
            for cl in sorted(strata[st]):
                gof[cl] = c % NG
                c += 1
        self.group = {k: gof[cluster_of(k[0])] for k in self.train}
        say(f'fold {fold}: {len(self.train)} training runs, {len(self.val)} held-out runs, inner groups {[sum(1 for k in self.train if self.group[k] == g) for g in range(NG)]}')

    def stream(self, m, split):
        """Standardised features of one stream and split, exactly as Data.shift builds them before the delay."""
        a = self.feats[m]['train'][split].astype(np.float32)
        mu, sd = self.data.norm[m]
        if not m.startswith(('llama', 'omni')):
            mu = a.mean(0)
        return (a - mu) / sd


class Design:
    def __init__(self, prep, pca, delays):
        self.p, self.delays = prep, list(delays)
        splits = sorted({k[0] for k in prep.data.n})
        self.Z, self.widths = {}, []
        kept = {}
        for m in prep.names:
            D = prep.data.dims[m]
            V = mu = None
            if pca is not None and D > pca:
                S = torch.zeros(D, D, dtype=torch.float64, device=DEV)
                s1 = torch.zeros(D, dtype=torch.float64, device=DEV)
                n = 0
                buf = []

                def flush():
                    nonlocal n
                    X = torch.from_numpy(np.concatenate(buf)).to(DEV).double()
                    S.add_(X.T @ X)
                    s1.add_(X.sum(0))
                    n += len(X)
                    buf.clear()

                for k in prep.train:
                    a = prep.stream(m, k[0])
                    nk = prep.data.n[k]
                    idx = np.clip(np.arange(nk) - T.DELAY, 0, len(a) - 1)
                    buf.append(a[idx][TRIM:nk - TRIM])
                    if sum(map(len, buf)) >= 8000:
                        flush()
                if buf:
                    flush()
                mu = s1 / n
                S.addr_(mu, mu, alpha=-n)
                ev, Q = torch.linalg.eigh(S)
                V = Q[:, -pca:].flip(1).float()
                kept[m] = float(ev[-pca:].sum() / ev.sum())
                mu = mu.float()
            for sp in splits:
                a = torch.from_numpy(prep.stream(m, sp)).to(DEV)
                self.Z[(m, sp)] = a if V is None else (a - mu) @ V
            self.widths.append(D if V is None else pca)
        self.dim = sum(self.widths) * len(self.delays)
        self.col_stream = torch.cat([torch.full((w * len(self.delays),), i, dtype=torch.long) for i, w in enumerate(self.widths)]).to(DEV)
        say(f'design: {self.dim} columns (widths {self.widths}, delays {self.delays}); variance kept by PCA ' + ', '.join(f'{m} {v:.3f}' for m, v in kept.items()))

    def __call__(self, key):
        n = self.p.data.n[key]
        t = torch.arange(n, device=DEV)
        cols = []
        for m in self.p.names:
            Z = self.Z[(m, key[0])]
            for d in self.delays:
                cols.append(Z[(t - d).clamp(0, len(Z) - 1)])
        return torch.cat(cols, 1)

    def y(self, key, s):
        return self.p.data.y[key][s].to(DEV).float()


class Stats:
    """Gram matrix and column sums over all training runs per inner group; cross-products per subject over the runs the subject has."""

    def __init__(self, prep, dz):
        self.p, self.dz = prep, dz
        d = dz.dim
        self.G = [torch.zeros(d, d, dtype=torch.float64, device=DEV) for _ in range(NG)]
        self.sx = torch.zeros(NG, d, dtype=torch.float64, device=DEV)
        self.cnt = [0] * NG
        self.B = torch.zeros(NG, NS, d, NO, dtype=torch.float64)
        self.sy = torch.zeros(NG, NS, NO, dtype=torch.float64)
        self.ny = np.zeros((NG, NS), dtype=np.int64)
        self.miss = {s: [] for s in SUBS}
        for g in range(NG):
            runs = [k for k in prep.train if prep.group[k] == g]
            B = torch.zeros(NS, d, NO, dtype=torch.float64, device=DEV)
            block, rows = [], 0

            def flush():
                X = torch.cat([b[0] for b in block])
                self.G[g].add_((X.T @ X).double())
                self.sx[g].add_(X.sum(0, dtype=torch.float64))
                self.cnt[g] += len(X)
                o = 0
                spans = []
                for x, k in block:
                    spans.append((o, o + len(x), k))
                    o += len(x)
                for j, s in enumerate(SUBS):
                    have = [(a, b, k) for a, b, k in spans if s in prep.data.y[k]]
                    if not have:
                        continue
                    Xs = X if len(have) == len(spans) else torch.cat([X[a:b] for a, b, _ in have])
                    Ys = torch.cat([dz.y(k, s)[TRIM:prep.data.n[k] - TRIM] for _, _, k in have])
                    B[j].add_((Xs.T @ Ys).double())
                    self.sy[g, j] += Ys.sum(0, dtype=torch.float64).cpu()
                    self.ny[g, j] += len(Ys)
                block.clear()

            for k in runs:
                X = dz(k)[TRIM:prep.data.n[k] - TRIM]
                block.append((X, k))
                rows += len(X)
                for s in SUBS:
                    if s not in prep.data.y[k]:
                        self.miss[s].append((k, g))
                if rows >= 4096:
                    flush()
                    rows = 0
            if block:
                flush()
            self.B[g] = B.cpu()
            del B
        say(f'statistics done: rows per group {self.cnt}; runs missing per subject {[len(self.miss[s]) for s in SUBS]}')

    def variants(self, groups):
        """Subjects that share the same Gram matrix on these groups -> list of (missing runs, subject indices)."""
        out = {}
        for j, s in enumerate(SUBS):
            m = tuple(k for k, g in self.miss[s] if g in groups)
            out.setdefault(m, []).append(j)
        return list(out.items())

    def centred(self, groups, missing, subs, scale=None):
        """Centred (and optionally column-scaled) Gram matrix, per-subject centred cross-products, column means and target means."""
        d = self.dz.dim
        G = self.G[groups[0]].clone()
        for g in groups[1:]:
            G.add_(self.G[g])
        sx = self.sx[list(groups)].sum(0)
        n = sum(self.cnt[g] for g in groups)
        for k in missing:
            X = self.dz(k)[TRIM:self.p.data.n[k] - TRIM]
            G.sub_((X.T @ X).double())
            sx = sx - X.sum(0, dtype=torch.float64)
            n -= len(X)
        mu = sx / n
        G.addr_(mu, mu, alpha=-n)
        B, ym = [], []
        for j in subs:
            nj = int(sum(self.ny[g, j] for g in groups))
            assert nj == n, ('row count of the subject and of the Gram matrix differ', nj, n)
            y_mean = (self.sy[list(groups), j].sum(0) / n).to(DEV)
            b = self.B[list(groups), j].sum(0).to(DEV)
            b.addr_(mu, y_mean, alpha=-n)
            if scale is not None:
                b.mul_(scale.double()[:, None])
            B.append(b)
            ym.append(y_mean)
        if scale is not None:
            G.mul_(scale.double()[:, None])
            G.mul_(scale.double()[None, :])
        mean_eig = float(torch.diagonal(G).sum() / d)
        return G, B, mu, ym, mean_eig


def solve(A, lam, rhs):
    M = A.clone()
    torch.diagonal(M).add_(lam)
    L, info = torch.linalg.cholesky_ex(M)
    assert int(info) == 0, f'Cholesky failed (info {int(info)}, lambda {lam:g})'
    del M
    return torch.cholesky_solve(rhs, L)


def inner_scores(st, dz, prep, dtype, scale=None):
    """Mean over the inner folds of the correlation per (strength, subject, parcel)."""
    d = dz.dim
    nk = len(KS)
    acc = torch.zeros(nk, NS, NO, dtype=torch.float64, device=DEV)
    wsum = torch.zeros(NS, dtype=torch.float64, device=DEV)
    for g in range(NG):
        train_groups = tuple(h for h in range(NG) if h != g)
        W = torch.zeros(d, nk, NS, NO, dtype=torch.float32, device=DEV)
        b0 = torch.zeros(nk, NS, NO, dtype=torch.float32, device=DEV)
        for missing, subs in st.variants(train_groups):
            G, B, mu, ym, me = st.centred(train_groups, missing, subs, scale)
            A = G.to(dtype)
            del G
            rhs = torch.cat(B, 1).to(dtype)
            del B
            for i, k in enumerate(KS):
                w = solve(A, me * 10 ** k, rhs)
                if scale is not None:
                    w = w * scale.to(dtype)[:, None]
                for c, j in enumerate(subs):
                    wj = w[:, c * NO:(c + 1) * NO]
                    W[:, i, j] = wj.float()
                    b0[i, j] = (ym[c] - mu @ wj.double()).float()
            del A, rhs
        Wf = W.reshape(d, -1)
        mom = torch.zeros(5, nk, NS, NO, dtype=torch.float64, device=DEV)      # sum p, sum p^2, sum y, sum y^2, sum p y
        cnt = torch.zeros(NS, dtype=torch.float64, device=DEV)
        for key in [k for k in prep.train if prep.group[k] == g]:
            n = prep.data.n[key]
            P = (dz(key)[TRIM:n - TRIM] @ Wf).reshape(n - 2 * TRIM, nk, NS, NO) + b0
            P = P.double()
            for j, s in enumerate(SUBS):
                if s not in prep.data.y[key]:
                    continue
                Y = dz.y(key, s)[TRIM:n - TRIM].double()
                Pj = P[:, :, j]
                mom[0, :, j] += Pj.sum(0)
                mom[1, :, j] += (Pj * Pj).sum(0)
                mom[2, :, j] += Y.sum(0)
                mom[3, :, j] += (Y * Y).sum(0)
                mom[4, :, j] += (Pj * Y[:, None, :]).sum(0)
                cnt[j] += len(Y)
        for j in range(NS):
            n = cnt[j]
            cov = mom[4, :, j] - mom[0, :, j] * mom[2, :, j] / n
            vp = mom[1, :, j] - mom[0, :, j] ** 2 / n
            vy = mom[3, :, j] - mom[2, :, j] ** 2 / n
            acc[:, j] += n * cov / torch.sqrt((vp * vy).clamp_min(1e-24))
        wsum += cnt
        del W, Wf, mom
    return acc / wsum[None, :, None]


def fit_final(st, dz, choice, dtype, scale=None, only=None):
    """Fit on all training rows with the chosen strength index per (subject, parcel).  only: bool (subject, parcel), the entries to solve for."""
    d = dz.dim
    W = torch.zeros(d, NS, NO, dtype=torch.float32, device=DEV)
    b0 = torch.zeros(NS, NO, dtype=torch.float32, device=DEV)
    groups = tuple(range(NG))
    for missing, subs in st.variants(groups):
        need = [c for c in range(len(subs)) if only is None or bool(only[subs[c]].any())]
        if not need:
            continue
        G, B, mu, ym, me = st.centred(groups, missing, subs, scale)
        A = G.to(dtype)
        del G
        for i, k in enumerate(KS):
            sel = []
            for c in need:
                j = subs[c]
                m = choice[j] == i
                if only is not None:
                    m = m & only[j]
                if m.any():
                    sel.append((c, j, torch.nonzero(m)[:, 0]))
            if not sel:
                continue
            rhs = torch.cat([B[c][:, idx] for c, _, idx in sel], 1).to(dtype)
            w = solve(A, me * 10 ** k, rhs)
            if scale is not None:
                w = w * scale.to(dtype)[:, None]
            o = 0
            for c, j, idx in sel:
                wj = w[:, o:o + len(idx)]
                o += len(idx)
                W[:, j, idx] = wj.float()
                b0[j, idx] = (ym[c][idx] - mu @ wj.double()).float()
        del A
    return W, b0


def predict_val(prep, dz, W, b0):
    out = {}
    Wf = W.reshape(dz.dim, -1)
    for key in prep.val:
        P = (dz(key) @ Wf).reshape(prep.data.n[key], NS, NO) + b0
        out[kstr(key)] = P.cpu().numpy().astype(np.float16)
    return out


def score(fold, preds):
    f = PB.Fold(fold)
    arrs = f.assemble(preds)
    r = np.zeros((NS, NO))
    for j in range(NS):
        mask = np.zeros(len(arrs[j]), bool)
        for _, sl, _ in f.run_slices(j):
            mask[sl] = True
        p = arrs[j][mask].astype(np.float64)
        y = f.Y[j][mask].astype(np.float64)
        p -= p.mean(0)
        y -= y.mean(0)
        r[j] = (p * y).sum(0) / np.sqrt(np.maximum((p * p).sum(0) * (y * y).sum(0), 1e-24))
    return r


def run(prep, name, args):
    pca, delays = CONFIGS[name]
    dtype = torch.float64 if args.double else torch.float32
    dz = Design(prep, pca, delays)
    st = Stats(prep, dz)
    info = {'config': name, 'fold': prep.fold, 'dim': dz.dim, 'pca': pca, 'delays': dz.delays, 'precision': str(dtype), 'ks': KS, 'train_runs': len(prep.train),
            'held_out_runs': len(prep.val), 'rows_per_group': st.cnt}
    if not args.banded:
        R = inner_scores(st, dz, prep, dtype)
        say('inner scores done')
        choice = R.argmax(0)
        info['inner_mean_r_by_strength'] = R.mean((1, 2)).tolist()
        info['inner_mean_r_chosen'] = float(R.max(0).values.mean())
        W, b0 = fit_final(st, dz, choice, dtype)
        tag = name
    else:
        g = np.random.default_rng(0)
        M = len(prep.names)
        draws = [np.ones(M)] + [M * g.dirichlet(np.full(M, 1.0 if i % 2 == 0 else 0.3)) for i in range(args.banded)]
        draws = [np.maximum(w, 1e-3) for w in draws]
        best = torch.full((NS, NO), -9.0, dtype=torch.float64, device=DEV)
        choice = torch.zeros(NS, NO, dtype=torch.long, device=DEV)
        which = torch.zeros(NS, NO, dtype=torch.long, device=DEV)
        for i, w in enumerate(draws):
            sc = torch.sqrt(torch.tensor(w, dtype=torch.float32, device=DEV))[dz.col_stream]
            R = inner_scores(st, dz, prep, dtype, sc)
            v, a = R.max(0)
            better = v > best
            best = torch.where(better, v, best)
            choice = torch.where(better, a, choice)
            which = torch.where(better, torch.full_like(which, i), which)
            say(f'draw {i + 1}/{len(draws)}: inner mean r {float(R.max(0).values.mean()):.4f}, running best {float(best.mean()):.4f}')
            if i == 0:
                info['inner_mean_r_uniform_weights'] = float(R.max(0).values.mean())
        info['inner_mean_r_chosen'] = float(best.mean())
        info['draws'] = [w.tolist() for w in draws]
        info['parcels_per_draw'] = torch.bincount(which.flatten(), minlength=len(draws)).tolist()
        W = torch.zeros(dz.dim, NS, NO, dtype=torch.float32, device=DEV)
        b0 = torch.zeros(NS, NO, dtype=torch.float32, device=DEV)
        for i in sorted(set(which.flatten().tolist())):
            only = which == i
            sc = torch.sqrt(torch.tensor(draws[i], dtype=torch.float32, device=DEV))[dz.col_stream]
            Wi, bi = fit_final(st, dz, choice, dtype, sc, only)
            W = torch.where(only[None], Wi, W)
            b0 = torch.where(only, bi, b0)
        tag = name + '_banded'
    info['strength_choice_counts'] = torch.bincount(choice.flatten(), minlength=len(KS)).tolist()
    preds = predict_val(prep, dz, W, b0)
    r = score(prep.fold, preds)
    info['score'] = float(r.mean())
    info['per_subject'] = r.mean(1).tolist()
    info['seconds'] = time.time() - T0
    if args.tag:
        tag += '_' + args.tag
    (OUT / 'preds').mkdir(parents=True, exist_ok=True)
    np.save(OUT / 'preds' / f'{tag}_f{prep.fold}.npy', preds)
    np.save(OUT / 'preds' / f'{tag}_f{prep.fold}_r.npy', r)
    (OUT / f'{tag}_f{prep.fold}.json').write_text(json.dumps(info, indent=1))
    say(f'RESULT fold {prep.fold} {tag}: held-out mean r {info["score"]:.4f}  per subject {np.round(r.mean(1), 4).tolist()}  inner {info["inner_mean_r_chosen"]:.4f}  '
        f'strength counts {info["strength_choice_counts"]}')


def selftest(prep):
    dz = Design(prep, None, [3])
    for key in (prep.train[0], prep.val[0]):
        a = dz(key).cpu().numpy()
        b = torch.cat([prep.data.x[key][m] for m in prep.names], 1).float().numpy()
        err = np.max(np.abs(a - b) / np.maximum(1.0, np.abs(b)))
        assert a.shape == b.shape and err < 2e-3, ('design differs from the trunk input', a.shape, b.shape, err)
    say('selftest 1 passed: at delay 3 the design equals the input of the trunk (to float16 rounding)')
    del dz
    dz = Design(prep, 16, [3, 4])
    st = Stats(prep, dz)
    ki = 4
    choice = torch.full((NS, NO), ki, dtype=torch.long, device=DEV)
    for dtype in (torch.float64, torch.float32):
        W, b0 = fit_final(st, dz, choice, dtype)
        for j, s in enumerate(SUBS):
            runs = [k for k in prep.train if s in prep.data.y[k]]
            X = torch.cat([dz(k)[TRIM:prep.data.n[k] - TRIM] for k in runs]).cpu().numpy().astype(np.float64)
            Y = torch.cat([dz.y(k, s)[TRIM:prep.data.n[k] - TRIM] for k in runs]).cpu().numpy().astype(np.float64)
            mx, my = X.mean(0), Y.mean(0)
            Xc = X - mx
            G = Xc.T @ Xc
            lam = np.trace(G) / dz.dim * 10 ** KS[ki]
            Wr = np.linalg.solve(G + lam * np.eye(dz.dim), Xc.T @ (Y - my))
            key = prep.val[0]
            Xv = dz(key).cpu().numpy().astype(np.float64)
            ref = (Xv - mx) @ Wr + my
            got = (Xv @ W[:, j].cpu().numpy().astype(np.float64)) + b0[j].cpu().numpy()
            err = np.abs(ref - got).max() / ref.std()
            assert err < (1e-4 if dtype == torch.float64 else 2e-3), (s, str(dtype), err)
            say(f'selftest 2: subject {s} ({len(runs)} runs), {dtype}: largest difference from an explicit float64 ridge {err:.2e} (in units of the prediction sd)')
    say('SELFTEST PASSED')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fold', type=int, required=True, choices=sorted(SRC))
    ap.add_argument('--configs', default='')
    ap.add_argument('--banded', type=int, default=0)
    ap.add_argument('--double', action='store_true')
    ap.add_argument('--tag', default='')
    ap.add_argument('--selftest', action='store_true')
    args = ap.parse_args()
    torch.manual_seed(0)
    prep = Prep(args.fold)
    if args.selftest:
        selftest(prep)
        return
    for name in args.configs.split(','):
        tag = name + ('_banded' if args.banded else '') + (('_' + args.tag) if args.tag else '')
        if (OUT / f'{tag}_f{args.fold}.json').exists():
            say(f'{tag} fold {args.fold}: exists, skipped')
            continue
        try:
            run(prep, name, args)
        except Exception as e:      # one failing configuration must not stop the others
            import traceback
            traceback.print_exc()
            say(f'FAILED fold {args.fold} {tag}: {type(e).__name__} {str(e)[:200]}')
        torch.cuda.empty_cache() if DEV.type == 'cuda' else None
    say(f'RIDGE_STIM_DONE fold {args.fold}')


if __name__ == '__main__':
    main()
