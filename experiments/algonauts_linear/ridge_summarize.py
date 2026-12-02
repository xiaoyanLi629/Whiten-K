#!/usr/bin/env python
"""ridge_summarize.py (q19): collects the battery comparisons and the ridge scores into ridge/q19_summary.json and applies the pre-specified readings H1-H3.
Run locally after copying outputs/omni/ridge/{*.json,battery/*/battery.json} to ridge/server/."""
import json
from pathlib import Path

D = Path(__file__).resolve().parent
S = D / 'server'
FOLDS = (5, 7, 2, 8)
CFG = json.loads((S / 'selected.json').read_text())['config']
out = {'selected': CFG, 'scores': {}, 'comparisons': {}}


def load(p):
    return json.loads(p.read_text())


for tag, short in ((CFG, 'ridge'), (CFG + '_banded', 'banded')):
    if not all((S / f'{tag}_f{f}.json').exists() for f in FOLDS):
        continue
    out['scores'][short] = {f: load(S / f'{tag}_f{f}.json')['score'] for f in FOLDS}
    for name in (f'snr_vs_{short}', f'pw_vs_{short}', f'{short}_vs_mse3e4', f'{short}_vs_mse9'):
        row = {}
        for f in FOLDS:
            p = S / 'battery' / f'q19_{name}_f{f}' / 'battery.json'
            if p.exists():
                b = load(p)
                row[f] = {'diff': b['difference']['diff'], 'ci': b['difference']['ci95'], 'cand': b['candidate']['score'], 'ctrl': b['control']['score'],
                          'runs': b['runs_scored']}
        out['comparisons'][name] = row
        if name.startswith('snr_vs_'):
            for f, r in row.items():
                assert abs(r['ctrl'] - out['scores'][short][f]) < 2e-4, ('score of the ridge run and of the battery differ', short, f, r['ctrl'], out['scores'][short][f])


def h1(row):
    conf = [row[2], row[8]]
    if all(r['ci'][0] > 0 and r['diff'] >= 0.005 for r in conf):
        return 'gain_survives_linear_baseline'
    if all(r['ci'][0] > 0 for r in conf):
        return 'above_linear_baseline_below_threshold'
    return 'withdraw_headline'


for short in out['scores']:
    out['H1_' + short] = h1(out['comparisons'][f'snr_vs_{short}'])
    r = out['comparisons'][f'{short}_vs_mse3e4']
    out['H2_' + short] = {f: ('linear_above_mse' if r[f]['ci'][0] > 0 else 'linear_below_mse' if r[f]['ci'][1] < 0 else 'not_distinguishable') for f in r}
(D / 'q19_summary.json').write_text(json.dumps(out, indent=1))
for k, v in out['scores'].items():
    print(f'{k:8s}', ' '.join(f'f{f} {v[f]:.4f}' for f in FOLDS))
for name, row in out['comparisons'].items():
    print(f'{name:18s}', ' | '.join(f"f{f} {r['diff']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]" for f, r in row.items()))
for k in out:
    if k.startswith('H'):
        print(k, out[k])
