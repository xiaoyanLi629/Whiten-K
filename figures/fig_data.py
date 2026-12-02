#!/usr/bin/env python
"""fig_data.py (2026-12-01): per-parcel accuracies and paired cluster-bootstrap draws for the figures.  CPU only, reads stored predictions and training targets.

    python scripts/omni/fig_data.py

For folds 5, 7, 2, 8 and every model: Pearson r per (subject, parcel) with the same ensembling and scoring as pe_battery.py (seed predictions scaled to unit std and averaged),
and 2000 cluster-bootstrap draws (runs resampled within film, same seed and order as pe_battery) of the overall score, shared by all models, so that any pair can be compared.
Also: the noise ceiling of fold 7, and for fold 5 the signal-to-noise basis stored by br_metric.py (spectrum and forward patterns) with the principal components of the training targets.
Output: outputs/omni/figdata/figdata.npz."""
import json
import sys
import time
from pathlib import Path

import numpy as np

P = Path('${PROJECT}')
sys.path.insert(0, str(P / 'scripts'))
sys.path.insert(0, str(P / 'scripts/omni'))
sys.path.insert(0, str(P / 'outputs/tournament/co/gpu3'))
import pe_battery as PB      # noqa: E402
import q17_extra as Q        # noqa: E402
import train_tribe as T      # noqa: E402

FOLDS, B = (5, 7, 2, 8), 2000
OUT = P / 'outputs/omni/figdata'
RID = P / 'outputs/omni/ridge/preds'
T0 = time.time()


def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)


sel = json.load(open(P / 'outputs/tournament/co/gpu3/q17_selected.json'))['corr_lr']
SPECS = {'ridge': None, 'banded': None, 'mse3e4': 'ea_mselr3e4', 'mse12': 'ea_mse', 'mse9': 'ea_mse9', 'recal': 'recal_mse',
         'corr': f'ea_corrlr{sel["corr"]}', 'corrmse': f'ea_corrmselr{sel["corrmse"]}', 'msecorr': f'ea_msecorrlr{sel["msecorr"]}', 'pw128': 'ea_pw12', 'snr128': 'full'}


def files(name, f):
    if name == 'ridge':
        return [RID / f'p128_F_f{f}.npy']
    if name == 'banded':
        return [RID / f'p128_F_banded_f{f}.npy']
    return Q.members(SPECS[name], f)


out, used = {}, {}
OUT.mkdir(parents=True, exist_ok=True)
for f in FOLDS:
    fold = PB.Fold(f, 'run')
    strata = fold.film
    models, ens = [], []
    for name in SPECS:
        fl = files(name, f)
        if not fl or not all(Path(p).exists() for p in fl):
            say(f'fold {f}: {name} has no predictions, skipped')
            continue
        mem = [fold.assemble(PB.load_dict(p), name) for p in fl]
        ens.append(PB.ensemble(mem, fold))
        models.append(name)
        used[f'{name}_f{f}'] = [str(p) for p in fl]
        say(f'fold {f}: loaded {name} ({len(fl)} members)')
    M = len(models)
    r, bs, bsub = np.zeros((M, 4, 1000), np.float32), np.zeros((M, B)), np.zeros((M, 4, B))
    C = []
    rng = np.random.default_rng(0)
    for c0 in range(0, B, 250):
        C.append(PB.boot_counts(fold.cluster, strata, min(250, B - c0), rng))
    ones = np.ones(fold.R)
    for m in range(M):
        n, s1, s2 = PB.moments(fold, [ens[m]])
        r[m] = PB.score_w(ones, n, s1, s2, np.eye(2)[0], np.eye(2)[1])
        d = []
        for c in C:
            d.append(PB.score_w(c, n, s1, s2, np.eye(2)[0], np.eye(2)[1]))          # (S, b, P)
        d = np.concatenate(d, 1)
        bs[m] = d.mean((0, 2))
        bsub[m] = d.mean(2)
        say(f'fold {f}: {models[m]} score {r[m].mean():.6f}')
    out[f'models_f{f}'] = np.array(models)
    out[f'r_f{f}'] = r
    out[f'boot_f{f}'] = bs
    out[f'bootsub_f{f}'] = bsub
    out['net'] = fold.net

out['ceiling_f7'] = np.load(PB.REFS / 'ceiling_f7.npy', allow_pickle=True)

# fold-5 bases: signal-to-noise directions stored by br_metric.py (forward pattern a = C_res v, with C_res = gls^-2) and principal components of the standardised training targets
mt = np.load(P / 'outputs/omni/arch/xsub/metric_f5.npy', allow_pickle=True).item()
V, mu, gls = mt['snr_V'].astype(np.float64), mt['snr_mu'], mt['gls'].astype(np.float64)
pat = np.zeros((4, 1000, 8))
for j in range(4):
    pat[j] = np.linalg.solve(gls[j], np.linalg.solve(gls[j], V[j][:, :8]))
out['snr_mu'] = mu
out['snr_pattern'] = pat.astype(np.float32)
say('signal-to-noise basis read; leading ratios', np.round(mu[:, :4], 2).tolist())

feats = T.load_features(['audio'])
data = T.Data(['audio'], feats, set(feats['audio']['train']))
keys = sorted(data.n)
train = [k for k in keys if not T.in_fold(k[0], 5)]
NT = T.N_TRIM
ev, comp = np.zeros((4, 1000)), np.zeros((4, 1000, 8))
for j, s in enumerate(T.SUBJECTS):
    Y = np.concatenate([data.y[k][s][NT:-NT].numpy() for k in train if s in data.y[k]]).astype(np.float64)
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)
    w, U = np.linalg.eigh(Y.T @ Y / len(Y))
    ev[j] = w[::-1]
    comp[j] = U[:, ::-1][:, :8]
    say(f'subject {s}: principal components from {len(Y)} training rows, leading share {w[-1] / w.sum():.3f}')
out['pca_ev'] = ev
out['pca_comp'] = comp.astype(np.float32)

np.savez_compressed(OUT / 'figdata.npz', **out)
json.dump(used, open(OUT / 'figdata_members.json', 'w'), indent=1)
say('FIGDATA_DONE')
