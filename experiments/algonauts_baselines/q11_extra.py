#!/usr/bin/env python
"""q11_extra.py (2026-11-30): the pre-registered comparisons of queue q11 (pre-specification log), orientation 'SNR minus plain MSE' (positive = SNR better), with the battery of
pe_battery.py (paired cluster bootstrap, 2000 resamples; run unit on Friends folds, stimulus segment on film folds), fixed ridge strength (K0 runs), CPU only.
SNR-128 at the default lr 3e-4 (em_t on fold 5, ea_full on the others) against plain MSE at lr 1e-4, 1.5e-4, 3e-4 (= ea_mse), 6e-4, 1e-3; and the matched-lr pairs SNR vs MSE at 1.5e-4 and 6e-4.
Output gpu3/battery/q11_<name>_f<fold>/ (battery.json + battery.md + DONE)."""
import json, os, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P = Path('${PROJECT}')
G = P / 'outputs/tournament/co/gpu3'
T = P / 'outputs/tribe'
PY = 'python3'
FOLDS, SEEDS = (5, 7, 2, 8), (0, 1, 2)


def run_path(spec, fold, seed):
    k0 = T / f'{spec}K0f{fold}s{seed}_cvfull' / f'oof_fold{fold}_seed{seed}.npy'
    if k0.exists():
        return k0
    sj = T / f'{spec}f{fold}s{seed}_cvfull' / f'summary_fold{fold}.json'
    if sj.exists():
        d = json.load(open(sj))
        ks = set(((d['seeds'][str(seed)].get('refit') or {}).get('k') or {}).values())
        if ks == {0.0}:
            return T / f'{spec}f{fold}s{seed}_cvfull' / f'oof_fold{fold}_seed{seed}.npy'
    return None


COMPS = [('snr_vs_mse_lr1e4', 'full', 'ea_mselr1e4'), ('snr_vs_mse_lr15e5', 'full', 'ea_mselr15e5'), ('snr_vs_mse_lr3e4', 'full', 'ea_mse'), ('snr_vs_mse_lr6e4', 'full', 'ea_mselr6e4'),
         ('snr_vs_mse_lr1e3', 'full', 'ea_mselr1e3'), ('snrlr15e5_vs_mselr15e5', 'ea_snrlr15e5', 'ea_mselr15e5'), ('snrlr6e4_vs_mselr6e4', 'ea_snrlr6e4', 'ea_mselr6e4')]
jobs = []
for fold in FOLDS:
    for name, c, k in COMPS:
        cs = ('em_t' if fold == 5 else 'ea_full') if c == 'full' else c
        cand = [run_path(cs, fold, s) for s in SEEDS]
        ctrl = [run_path(k, fold, s) for s in SEEDS]
        jobs.append((f'q11_{name}_f{fold}', fold, cand, ctrl, all(cand) and all(ctrl)))


def one(j):
    name, fold, cand, ctrl, ready = j
    out = G / 'battery' / name
    if (out / 'DONE').exists():
        return name, 'exists'
    if not ready:
        return name, 'not ready'
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(P / 'scripts/omni/pe_battery.py'), '--fold', str(fold), '--name', name, '--cand', *[f'npy:{p}' for p in cand], '--ref', 'none', '--v2', '--boot', '2000', '--out', str(out),
           '--ctrl', *[f'npy:{p}' for p in ctrl]]
    env = dict(os.environ, OMP_NUM_THREADS='6', MKL_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', CUDA_VISIBLE_DEVICES='')
    r = subprocess.run(cmd, cwd=P, env=env, stdout=open(out / 'log.txt', 'w'), stderr=subprocess.STDOUT)
    if r.returncode == 0:
        (out / 'DONE').write_text('ok')
    return name, f'rc={r.returncode}'


with ThreadPoolExecutor(6) as ex:
    for name, st in ex.map(one, jobs):
        print(name, st, flush=True)
print('Q11_EXTRA_DONE')
