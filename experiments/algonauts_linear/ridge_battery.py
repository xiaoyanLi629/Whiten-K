#!/usr/bin/env python
"""ridge_battery.py (q19): the pre-specified comparisons of the linear ridge baselines with the networks, with pe_battery.py (paired cluster bootstrap, 2000 resamples).

    python outputs/omni/ridge/ridge_battery.py CONFIG [--banded] [--folds 5,7,2,8]

Comparisons (candidate minus control): SNR K=128 minus ridge; PCA-white 128 minus ridge; ridge minus MSE (lr 3e-4, 12 epochs); ridge minus MSE (default lr, 9 epochs).
The members of the network ensembles are chosen by the rule of q17_extra.members.  Output: outputs/omni/ridge/battery/q19_<name>_f<fold>/."""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

P = Path('${PROJECT}')
G = P / 'outputs/tournament/co/gpu3'
R = P / 'outputs/omni/ridge'
PY = 'python3'
sys.path.insert(0, str(G))
import q17_extra as Q      # noqa: E402


def main():
    cfg = sys.argv[1]
    banded = '--banded' in sys.argv
    folds = [int(v) for v in sys.argv[sys.argv.index('--folds') + 1].split(',')] if '--folds' in sys.argv else [5, 7, 2, 8]
    tag = cfg + ('_banded' if banded else '')
    short = 'banded' if banded else 'ridge'
    jobs = []
    for f in folds:
        ridge = [R / 'preds' / f'{tag}_f{f}.npy']
        assert ridge[0].exists(), ridge[0]
        nets = {n: Q.members(n, f) for n in ('full', 'ea_pw12', 'ea_mselr3e4', 'ea_mse9')}
        assert all(nets.values()), (f, {n: v is not None for n, v in nets.items()})
        for name, cand, ctrl in ((f'snr_vs_{short}', nets['full'], ridge), (f'pw_vs_{short}', nets['ea_pw12'], ridge), (f'{short}_vs_mse3e4', ridge, nets['ea_mselr3e4']),
                                 (f'{short}_vs_mse9', ridge, nets['ea_mse9'])):
            jobs.append((f'q19_{name}_f{f}', f, cand, ctrl))

    def one(j):
        name, fold, cand, ctrl = j
        out = R / 'battery' / name
        if (out / 'DONE').exists():
            return name, 'exists'
        out.mkdir(parents=True, exist_ok=True)
        cmd = [PY, str(P / 'scripts/omni/pe_battery.py'), '--fold', str(fold), '--name', name, '--cand', *[f'npy:{p}' for p in cand], '--ref', 'none', '--boot', '2000',
               '--cluster', 'run', '--out', str(out), '--ctrl', *[f'npy:{p}' for p in ctrl]]
        env = dict(os.environ, OMP_NUM_THREADS='8', MKL_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', CUDA_VISIBLE_DEVICES='')
        r = subprocess.run(cmd, cwd=P, env=env, stdout=open(out / 'log.txt', 'w'), stderr=subprocess.STDOUT)
        if r.returncode == 0:
            (out / 'DONE').write_text('ok')
        return name, f'rc={r.returncode}'

    bad = 0
    with ThreadPoolExecutor(int(os.environ.get('Q19_PAR', 8))) as ex:
        for name, st in ex.map(one, jobs):
            print(name, st, flush=True)
            bad += st not in ('exists', 'rc=0')
    print(f'Q19_BATTERY_DONE problems={bad}')


if __name__ == '__main__':
    main()
