#!/usr/bin/env python
"""q17_extra.py STAGE (2026-11-30; pre-specification log): the comparisons of q17 with the battery of pe_battery.py (paired cluster bootstrap, 2000 resamples), CPU only.
Orientation: candidate minus control.  'full' = SNR-128 at the default learning rate 1e-3 (em_t on fold 5, ea_full elsewhere); 'ea_mse' = plain MSE at 1e-3; 'ea_pw12' = PCA-white 128 with the K-wide head.
STAGE 1  (after queue q17a) learning-rate grid and matched rates; full-width PCA-white (ea_pwf128); PCA-white against MSE; correlation-loss family on the development folds 5 and 7.
STAGE 2  (after queue q17b) SNR-128 against every correlation-loss arm at its selected rate on all four folds.
STAGE r  (after an_recal.py) recalibrated MSE and SNR-128.
STAGE e  Friends folds 5 and 2 resampled by whole episodes.
Output gpu3/battery/q17_<name>_f<fold>/ (battery.json + battery.md + DONE)."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

P = Path('${PROJECT}')
G = P / 'outputs/tournament/co/gpu3'
T = P / 'outputs/tribe'
R = P / 'outputs/omni/arch/recal_q17'
PY = 'python3'
FOLDS, SEEDS = (5, 7, 2, 8), (0, 1, 2)
CORR_ARMS, CORR_LRS = ('corr', 'corrmse', 'msecorr'), ('3e4', '1e3', '3e3')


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


def members(spec, fold):
    if spec == 'full':
        spec = 'em_t' if fold == 5 else 'ea_full'
    if spec.startswith('recal_'):
        out = [R / f'{spec}_f{fold}_s{s}.npy' for s in SEEDS]
        return out if all(p.exists() for p in out) else None
    out = [run_path(spec, fold, s) for s in SEEDS]
    return out if all(out) else None


def comparisons(stage):
    c = []                                                                    # (name, folds, candidate, control, cluster)
    if stage == '1':
        for lr in ('1e4', '15e5', '3e4', '6e4', '1e3'):
            c.append((f'snr_vs_mselr{lr}', FOLDS, 'full', f'ea_mselr{lr}', 'run'))
        for lr in ('15e5', '3e4', '6e4'):
            c.append((f'snrlr{lr}_vs_mselr{lr}', FOLDS, f'ea_snrlr{lr}', f'ea_mselr{lr}', 'run'))
        for name, a, b in (('pwf_vs_mse', 'ea_pwf128', 'ea_mse'), ('pwf_vs_pw', 'ea_pwf128', 'ea_pw12'), ('pwf_vs_snr', 'ea_pwf128', 'full'), ('pw_vs_mse', 'ea_pw12', 'ea_mse'), ('snr_vs_mse', 'full', 'ea_mse')):
            c.append((name, FOLDS, a, b, 'run'))
        for arm in CORR_ARMS:
            for lr in CORR_LRS:
                c.append((f'{arm}lr{lr}_vs_mse', (5, 7), f'ea_{arm}lr{lr}', 'ea_mse', 'run'))
    elif stage == '2':
        sel = json.load(open(G / 'q17_selected.json'))['corr_lr']
        for arm in CORR_ARMS:
            c.append((f'snr_vs_{arm}', FOLDS, 'full', f'ea_{arm}lr{sel[arm]}', 'run'))
            c.append((f'{arm}_vs_mse', FOLDS, f'ea_{arm}lr{sel[arm]}', 'ea_mse', 'run'))
    elif stage == 'c':                                                        # q17c: the correlation-loss arms at lr 1e-4 on the development folds (post hoc extension, pre-specification log)
        for arm in CORR_ARMS:
            c.append((f'{arm}lr1e4_vs_mse', (5, 7), f'ea_{arm}lr1e4', 'ea_mse', 'run'))
    elif stage == 's':                                                        # check (c) of the q17 note: statistics from the training splits only (ea_stat) against the recipe, SNR-128
        c.append(('stat_vs_snr', (5, 7), 'ea_stat', 'full', 'run'))
    elif stage == 'r':
        for name, a, b in (('recalmse_vs_mse', 'recal_mse', 'ea_mse'), ('snr_vs_recalmse', 'full', 'recal_mse'), ('recalsnr_vs_recalmse', 'recal_snr', 'recal_mse'), ('recalsnr_vs_snr', 'recal_snr', 'full')):
            c.append((name, FOLDS, a, b, 'run'))
    elif stage == 'e':
        for name, a, b in (('ep_snr_vs_mse', 'full', 'ea_mse'), ('ep_pw_vs_mse', 'ea_pw12', 'ea_mse')):
            c.append((name, (5, 2), a, b, 'episode'))
    else:
        raise SystemExit('stage 1, 2, c, r or e')
    return c


def one(j):
    name, fold, cand, ctrl, cluster = j
    out = G / 'battery' / name
    if (out / 'DONE').exists():
        return name, 'exists'
    if cand is None or ctrl is None:
        return name, 'not ready'
    out.mkdir(parents=True, exist_ok=True)
    cmd = [PY, str(P / 'scripts/omni/pe_battery.py'), '--fold', str(fold), '--name', name, '--cand', *[f'npy:{p}' for p in cand], '--ref', 'none', '--boot', '2000', '--cluster', cluster, '--out', str(out),
           '--ctrl', *[f'npy:{p}' for p in ctrl]]
    env = dict(os.environ, OMP_NUM_THREADS='6', MKL_NUM_THREADS='6', OPENBLAS_NUM_THREADS='6', CUDA_VISIBLE_DEVICES='')
    r =subprocess.run(cmd, cwd=P, env=env, stdout=open(out / 'log.txt', 'w'), stderr=subprocess.STDOUT)
    if r.returncode == 0:
        (out / 'DONE').write_text('ok')
    return name, f'rc={r.returncode}'


def main():
    stage = sys.argv[1]
    jobs = [(f'q17_{n}_f{f}', f, members(a, f), members(b, f), cl) for n, folds, a, b, cl in comparisons(stage) for f in folds]
    bad = 0
    with ThreadPoolExecutor(int(os.environ.get('Q17_PAR', 6))) as ex:
        for name, st in ex.map(one, jobs):
            print(name, st, flush=True)
            bad += st not in ('exists', 'rc=0')
    print(f'Q17_EXTRA_STAGE_{stage}_DONE problems={bad}')


if __name__ == '__main__':
    main()
