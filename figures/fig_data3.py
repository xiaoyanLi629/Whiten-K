#!/usr/bin/env python
"""fig_data3.py (2026-12-01): inputs of the redrawn Figures 1-3.  CPU only.
 1  widths of the eight feature streams of fold 5 and the stored arguments of one run;
 2  subject 1, training runs of fold 5: covariance of the response, of the part predicted from the other subjects, and of the remainder (as br_metric.py);
 3  subject 1, two held-out runs of fold 5: response, SNR-128 and MSE (9 epochs) ensemble predictions for the best-predicted parcel of every network;
 4  THINGS (q7) and Perturb-seq (q8): score of every arm in every cell (mean over seeds of the stored r_seed).
Output: outputs/omni/figdata/figdata3.npz, figdata3.json."""
import glob, json, os, re, sys, time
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
out, info = {}, {}
# ---- 4 cells
cells = {}
for ds, pat in (('things', 'outputs/things/q7/*.npz'), ('perturb', 'outputs/perturb/q8/*.npz')):
    for fn in sorted(glob.glob(str(P / pat))):
        m = re.match(r'(.+)_f(\d)_([a-z]+\d*)\.npz$', os.path.basename(fn))
        if not m:
            continue
        cell, arm = f'{m.group(1)}|{m.group(2)}', m.group(3)
        try:
            cells.setdefault(ds, {}).setdefault(cell, {})[arm] = float(np.mean(np.load(fn)['r_seed']))
        except Exception as e:
            say('skip', fn, e)
    say(ds, 'cells', len(cells.get(ds, {})), 'arms', sorted({a for c in cells.get(ds, {}).values() for a in c}))
info['cells'] = cells
# ---- 1 run arguments
for tag in ('ea_fullf7s0_cvfull', 'ea_mse9K0f7s0_cvfull'):
    h = P / 'outputs/tribe' / tag / 'hist_fold7.json'
    if h.exists():
        d = json.load(open(h))
        info['hist_' + tag] = {k: (v if not isinstance(v, (list, dict)) else str(type(v).__name__)) for k, v in d.items()} if isinstance(d, dict) else str(type(d))
        if isinstance(d, dict) and 'args' in d:
            info['args_' + tag] = d['args']
logs = sorted(glob.glob(str(P / 'outputs/tournament/co/gpu3/logs/*ea_full*f7*')) + glob.glob(str(P / 'outputs/tribe/logs/*ea_full*f7*')))[:2]
for lg in logs:
    try:
        txt = open(lg, errors='ignore').read()
        info['log_' + os.path.basename(lg)] = [l[:400] for l in txt.split('\n') if re.search(r'MambaBlock|Namespace|BR_METRIC|params|argv', l)][:8]
    except Exception as e:
        say('log', e)
# ---- 3 time series
fold = PB.Fold(5, 'run')
ens = {name: PB.ensemble([fold.assemble(PB.load_dict(p), name) for p in Q.members(spec, 5)], fold) for name, spec in (('snr', 'full'), ('mse', 'ea_mse9'))}
j = 0
n, s1, s2 = PB.moments(fold, [ens['snr']])
r = PB.score_w(np.ones(fold.R), n, s1, s2, np.eye(2)[0], np.eye(2)[1])[j]
pick = [int(np.where(fold.net == k)[0][np.argmax(r[fold.net == k])]) for k in range(7)]
runs = list(fold.run_slices(j))[:2]
for i, (rr, sl, full) in enumerate(runs):
    out[f'ts_y_{i}'] = fold.Y[j][full][:, pick].astype(np.float32)
    for name in ens:
        a = ens[name][j][full][:, pick]
        out[f'ts_{name}_{i}'] = a.astype(np.float32)
    info[f'ts_run_{i}'] = fold.keys[rr]
out['ts_parcels'] = np.array(pick)
out['ts_r'] = r[pick].astype(np.float32)
say('time series', info.get('ts_run_0'), pick, np.round(r[pick], 3).tolist())
# ---- 1 feature widths and 2 covariances
names = ['llama', 'llama_w2048_pca512', 'w2vbert', 'whisper_l3_pca256', 'vjepa', 'clip_l_pca512', 'omni30ft_video_l5', 'omni30ft_audio_l5']
feats = T.load_features(names)
info['dims'] = {m: int(next(iter(feats[m]['train'].values())).shape[1]) for m in names}
info['delay'] = int(T.DELAY)
say('dims', info['dims'], 'delay', T.DELAY)
data = T.Data(['w2vbert'], {'w2vbert': feats['w2vbert']}, set(feats['w2vbert']['train']))
keys = sorted(data.n)
train = [k for k in keys if not T.in_fold(k[0], 5)]
yx = np.load(P / 'outputs/omni/arch/xsub/xsub_f5_yx.npy', allow_pickle=True).item()
st = np.load(P / 'outputs/omni/arch/xsub/xsub_f5_stats.npy', allow_pickle=True).item()
NT, s = T.N_TRIM, T.SUBJECTS[0]
O = 1000
Cx, Cr, Cy, sx, sr, sy, cnt = np.zeros((O, O)), np.zeros((O, O)), np.zeros((O, O)), np.zeros(O), np.zeros(O), np.zeros(O), 0
for k in train:
    nm = f'{k[0]}|{k[1]}'
    if s not in data.y[k] or not st['has'][nm][0]:
        continue
    y = data.y[k][s][NT:-NT].double().cpu().numpy()
    x = yx[nm][s][NT:-NT].astype(np.float64)
    r_ = y - x
    Cx += x.T @ x; Cr += r_.T @ r_; Cy += y.T @ y; sx += x.sum(0); sr += r_.sum(0); sy += y.sum(0); cnt += len(y)
out['C_sig'] = (Cx / cnt - np.outer(sx / cnt, sx / cnt)).astype(np.float32)
out['C_res'] = (Cr / cnt - np.outer(sr / cnt, sr / cnt)).astype(np.float32)
out['C_y'] = (Cy / cnt - np.outer(sy / cnt, sy / cnt)).astype(np.float32)
info['cov_rows'] = int(cnt)
say('covariances from', cnt, 'rows; trace shared', float(np.trace(out['C_sig'])), 'remainder', float(np.trace(out['C_res'])), 'response', float(np.trace(out['C_y'])))
np.savez_compressed(P / 'outputs/omni/figdata/figdata3.npz', **out)
json.dump(info, open(P / 'outputs/omni/figdata/figdata3.json', 'w'), indent=1)
say('FIGDATA3_DONE')
