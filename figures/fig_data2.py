#!/usr/bin/env python
"""fig_data2.py (2026-12-01): per-parcel accuracies of the K-sweep arms (q5) and of the full-width PCA-white arm, and the share of every parcel's training variance carried by each
principal-component rank band (fold 5, training rows).  CPU only.  Output: outputs/omni/figdata/figdata2.npz."""
import json, sys, time
from pathlib import Path
import numpy as np
P = Path('${PROJECT}')
for d in ('scripts', 'scripts/omni', 'outputs/tournament/co/gpu3'):
    sys.path.insert(0, str(P / d))
import pe_battery as PB
import q17_extra as Q
import train_tribe as T
T0 = time.time()
def say(*a):
    print(f'[{time.time() - T0:6.0f}s]', *a, flush=True)
FOLDS = (5, 7, 2, 8)
ARMS = {**{f'pwk{K}': f'ea_pwk{K}' for K in (32, 64, 256, 512)}, **{f'snrk{K}': f'ea_snrk{K}' for K in (32, 64, 256, 512)}, 'pwf128': 'ea_pwf128'}
out, used = {}, {}
for f in FOLDS:
    fold = PB.Fold(f, 'run')
    names, rs = [], []
    for name, spec in ARMS.items():
        mem = Q.members(spec, f)
        if not mem or not all(Path(p).exists() for p in mem):
            say(f'fold {f}: {name} missing, skipped'); continue
        ens = PB.ensemble([fold.assemble(PB.load_dict(p), name) for p in mem], fold)
        n, s1, s2 = PB.moments(fold, [ens])
        r = PB.score_w(np.ones(fold.R), n, s1, s2, np.eye(2)[0], np.eye(2)[1])
        names.append(name); rs.append(r.astype(np.float32)); used[f'{name}_f{f}'] = [str(p) for p in mem]
        say(f'fold {f}: {name} score {r.mean():.6f}')
    out[f'models_f{f}'] = np.array(names); out[f'r_f{f}'] = np.stack(rs)
feats = T.load_features(['audio'])
data = T.Data(['audio'], feats, set(feats['audio']['train']))
keys = sorted(data.n)
train = [k for k in keys if not T.in_fold(k[0], 5)]
NT = T.N_TRIM
BANDS = ((0, 5), (5, 20), (20, 64), (64, 128), (128, 256), (256, 512), (512, 1000))
share = np.zeros((4, len(BANDS), 1000))
for j, s in enumerate(T.SUBJECTS):
    Y = np.concatenate([data.y[k][s][NT:-NT].numpy() for k in train if s in data.y[k]]).astype(np.float64)
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)
    w, U = np.linalg.eigh(Y.T @ Y / len(Y))
    w, U = w[::-1], U[:, ::-1]
    for b, (lo, hi) in enumerate(BANDS):
        share[j, b] = (U[:, lo:hi] ** 2 * w[lo:hi]).sum(1)
    say(f'subject {s}: band shares sum to {share[j].sum(0).mean():.6f}')
out['band_share'] = share.astype(np.float32)
np.savez_compressed(P / 'outputs/omni/figdata/figdata2.npz', **out)
json.dump(used, open(P / 'outputs/omni/figdata/figdata2_members.json', 'w'), indent=1)
say('FIGDATA2_DONE')
