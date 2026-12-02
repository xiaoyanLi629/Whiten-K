#!/usr/bin/env python
"""an_recal.py (2026-11-30; pre-specification log, CPU check (a) of q17): how much of the Algonauts gain of the whitened losses does a per-rank-band recalibration of the plain-MSE predictions recover?

    python outputs/tournament/co/gpu3/run_with_fold8.py an_recal.py OUT_DIR          (CPU only; writes only into OUT_DIR)

For every subject, six positive gains (one per variance-rank band 1-5, 6-20, 21-64, 65-128, 129-256, 257-1000 of the principal components of the training targets) are fitted to the plain-MSE
predictions of the development folds 5 and 7 (mean of three seeds in the model's output units; objective: mean over parcels of the held-out Pearson r, averaged over the two folds) and applied,
in each fold's own training basis, to every seed of the confirmatory folds 2 and 8 (and of folds 5 and 7, which are then in-sample).  The same is done for SNR-128.  The recalibrated predictions
are written in the format of the oof files, so the comparisons are made with the usual battery (pe_battery.py)."""
import os
import sys
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '16')
os.environ.setdefault('TRIBE_THREADS', '16')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import json

import numpy as np

HERE = Path('${PROJECT}/scripts/omni')
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import pe_battery as PB            # noqa: E402
import an_perdir as AP             # noqa: E402  (run_path, spec_of)

NT, NS, SEEDS = PB.N_TRIM, PB.NS, (0, 1, 2)
BANDS = [(0, 5), (5, 20), (20, 64), (64, 128), (128, 256), (256, 1000)]
DEV, CONF = (5, 7), (2, 8)


def main():
    import torch
    import train_tribe as T
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(16)
    feats = T.load_features(['audio'])
    data = T.Data(['audio'], feats, set(feats['audio']['train']))
    keys = sorted(data.n)
    store = {}
    for F in DEV + CONF:
        fold = PB.Fold(F)
        train_keys = [k for k in keys if not T.in_fold(k[0], F)]
        assert {f'{k[0]}|{k[1]}' for k in keys if T.in_fold(k[0], F)} == set(fold.keys), F
        E = []
        for j, s in enumerate(T.SUBJECTS):
            C, sy, n = torch.zeros(1000, 1000, dtype=torch.float64), torch.zeros(1000, dtype=torch.float64), 0
            for k in train_keys:
                if s in data.y[k]:
                    y = data.y[k][s][NT:-NT].double().cpu()
                    C += y.T @ y
                    sy += y.sum(0)
                    n += len(y)
            C = C / n - torch.outer(sy / n, sy / n)
            E.append(torch.linalg.eigh(C)[1].flip(1).float())
        mem = {}
        for m in ('mse', 'snr'):
            paths = [AP.run_path(AP.spec_of(m, F), F, s) for s in SEEDS]
            assert all(p is not None and p.exists() for p in paths), (F, m, paths)
            mem[m] = [fold.assemble(PB.load_spec(f'npy:{p}', F), f'{m} seed {s}') for p, s in zip(paths, SEEDS)]
            print(f'fold {F} {m}: ' + ', '.join(p.parent.name for p in paths), flush=True)
        masks = []
        for j in range(NS):
            mask = np.zeros(len(fold.Y[j]), bool)
            for r, sl, _ in fold.run_slices(j):
                mask[sl] = True
            masks.append(mask)
        store[F] = dict(fold=fold, E=E, mem=mem, masks=masks, std=[torch.from_numpy(np.asarray(data.std[s], np.float32)) for s in T.SUBJECTS])

    def components(P, E_):
        return [(P @ E_[:, a:b]) @ E_[:, a:b].T for a, b in BANDS]

    gains = {}
    for m in ('mse', 'snr'):
        gains[m] = []
        for j in range(NS):
            stats = []
            for F in DEV:
                S = store[F]
                mask = S['masks'][j]
                P = torch.from_numpy(sum(S['mem'][m][s][j][mask] for s in range(len(SEEDS))) / len(SEEDS)).float()
                Y = torch.from_numpy(S['fold'].Y[j][mask]).float() / S['std'][j]
                P = P - P.mean(0)
                yc = Y - Y.mean(0)
                C = torch.stack(components(P, S['E'][j]))                       # [6, n, 1000]
                c = torch.einsum('bnp,np->pb', C, yc).double()
                M = torch.stack([torch.einsum('bnp,np->pb', C, C[a]) for a in range(len(BANDS))], 2).double()
                stats.append((c, M, (yc.double() ** 2).sum(0).sqrt()))
                del C

            def score(g):
                v = 0.0
                for c, M, yn in stats:
                    den = torch.einsum('pba,b,a->p', M, g, g).clamp_min(1e-20).sqrt()
                    v = v + ((c @ g) / (den * yn)).mean()
                return v / len(stats)
            th = torch.zeros(len(BANDS), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.Adam([th], lr=0.03)
            for _ in range(1000):
                loss = -score(th.exp())
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                g = th.exp()
                g = g / g[1]                                                    # scale is irrelevant for r; report relative to ranks 6-20
                before, after = float(score(torch.ones(len(BANDS), dtype=torch.float64))), float(score(g))
            gains[m].append(g.float())
            print(f'{m} sub-0{T.SUBJECTS[j]}: development-fold mean r {before:.4f} -> {after:.4f}; gains (relative to ranks 6-20) {[round(float(x), 3) for x in g]}', flush=True)
    json.dump({m: [[float(x) for x in g] for g in gains[m]] for m in gains}, open(out / 'gains.json', 'w'), indent=1)
    for F in DEV + CONF:
        S = store[F]
        fold = S['fold']
        for m in ('mse', 'snr'):
            for si, s_ in enumerate(SEEDS):
                new = []
                for j in range(NS):
                    P = torch.from_numpy(S['mem'][m][si][j]).float()
                    Pm = P.mean(0)
                    Q = sum(g * C for g, C in zip(gains[m][j], components(P - Pm, S['E'][j]))) + Pm
                    new.append(Q.numpy().astype(np.float32))
                d = {}
                for r, key in enumerate(fold.keys):
                    a = np.full((int(fold.n[r]), NS, 1000), np.nan, np.float32)
                    for j in range(NS):
                        if r in fold.runs[j]:
                            i = fold.runs[j].index(r)
                            a[:, j] = new[j][fold.starts[j][i]:fold.starts[j][i + 1]]
                    d[key] = a
                np.save(out / f'recal_{m}_f{F}_s{s_}.npy', d, allow_pickle=True)
        print(f'fold {F}: recalibrated predictions written', flush=True)
    print('AN_RECAL_DONE')


if __name__ == '__main__':
    main()
