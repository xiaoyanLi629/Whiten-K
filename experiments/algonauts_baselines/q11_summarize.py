# -*- coding: utf-8 -*-
"""q11_summarize.py (2026-11-30): reads the seven battery comparisons per fold of q11 (Algonauts: plain MSE retuned over the learning rate) and applies the reading rules of the README note
of 2026-11-30 11:25, written before any q11 job: (A) the tuned plain MSE is the learning rate with the highest mean three-seed ensemble score on the development folds 5 and 7; the main comparison is SNR-128
(default learning rate, 1e-3) minus tuned MSE.  Corrected 2026-11-30 (pre-specification log): the default rate of the recipe is 1e-3, not 3e-4 as the first version of this script and of the note assumed;
the comparison 'snr_vs_mse_lr3e4' of q11_extra.py used the default runs and duplicates 'snr_vs_mse_lr1e3', so it is no longer read; no run at a true 3e-4 was part of q11, per fold with the paired cluster-bootstrap interval; (B) sensitivity: the scores of both losses per learning rate and their range; (C) matched-learning-rate pairs (1.5e-4, 6e-4).
Predictions: (1) the range of the plain-MSE score over learning rates is larger than that of SNR; (2) against the tuned MSE the SNR gain is positive with the interval above 0 on all four folds;
(3) reading: folds 2 and 8 gain >= +0.005 with the interval above 0 -> robust to retuning; between 0 and +0.005 -> shrinks but positive; interval includes 0 on a confirmatory fold -> part of the gain came from the learning rate.
usage: python3 -I q11_summarize.py DIR_WITH_battery_folders OUT.json     (folders named q11_<comparison>_f<fold>/battery.json)"""
import json
import os
import sys

D = sys.argv[1]
FOLDS = (5, 7, 2, 8)
LRS = [('1e4', '1e-4'), ('15e5', '1.5e-4'), ('6e4', '6e-4'), ('1e3', '1e-3')]
DEF = '1e3'


def B(name, f):
    return json.load(open('%s/q11_%s_f%d/battery.json' % (D, name, f)))


mse_score, snr_default, diff_vs = {}, {}, {}
for f in FOLDS:
    for tag, lab in LRS:
        b = B('snr_vs_mse_lr%s' % tag, f)
        mse_score[(f, tag)] = b['control']['score']
        snr_default[f] = b['candidate']['score']
        diff_vs[(f, tag)] = (b['difference']['diff'], b['difference']['ci95'])
tuned = max((t for t, _ in LRS), key=lambda t: (mse_score[(5, t)] + mse_score[(7, t)]) / 2)
res = dict(tuned_lr=dict(LRS)[tuned], mse_score={('f%d_lr%s' % k): v for k, v in mse_score.items()}, snr_default={('f%d' % f): v for f, v in snr_default.items()}, main={}, vs_default_mse={}, matched={})
print('(A) tuned plain MSE: lr %s (mean dev-fold score %.4f; default 1e-3: %.4f)' % (dict(LRS)[tuned], (mse_score[(5, tuned)] + mse_score[(7, tuned)]) / 2, (mse_score[(5, DEF)] + mse_score[(7, DEF)]) / 2))
print('    mean ensemble score of plain MSE by learning rate (dev folds 5, 7 | confirmatory folds 2, 8):')
for tag, lab in LRS:
    print('      lr %-6s %.4f | %.4f' % (lab, (mse_score[(5, tag)] + mse_score[(7, tag)]) / 2, (mse_score[(2, tag)] + mse_score[(8, tag)]) / 2))
robust_flags = []
for f in FOLDS:
    d, c = diff_vs[(f, tuned)]
    res['main'][str(f)] = dict(diff=d, ci=c, mse_tuned=mse_score[(f, tuned)], snr=snr_default[f])
    d0, c0 = diff_vs[(f, DEF)]
    res['vs_default_mse'][str(f)] = dict(diff=d0, ci=c0)
    print('    fold %d: SNR-128 %.4f minus tuned MSE %.4f = %+.4f [%+.4f, %+.4f]   (against the default-lr MSE: %+.4f [%+.4f, %+.4f])' % (f, snr_default[f], mse_score[(f, tuned)], d, c[0], c[1], d0, c0[0], c0[1]))
    if f in (2, 8):
        robust_flags.append('robust' if (d >= 0.005 and c[0] > 0) else ('shrinks' if c[0] > 0 else 'includes_zero'))
print('(B) range over learning rates of the 3-seed ensemble score (common learning rates 1.5e-4, 6e-4, 1e-3):')
ranges = {}
for f in FOLDS:
    snr_by = {DEF: snr_default[f]}
    for tag, nm in (('15e5', 'snrlr15e5_vs_mselr15e5'), ('6e4', 'snrlr6e4_vs_mselr6e4')):
        snr_by[tag] = B(nm, f)['candidate']['score']
    mse_by = {t: mse_score[(f, t)] for t in ('15e5', '6e4', DEF)}
    ranges[f] = (max(mse_by.values()) - min(mse_by.values()), max(snr_by.values()) - min(snr_by.values()))
    print('    fold %d: MSE %s (range %.4f) | SNR %s (range %.4f)' % (f, ' '.join('%.4f' % mse_by[t] for t in ('15e5', '6e4', DEF)), ranges[f][0], ' '.join('%.4f' % snr_by[t] for t in ('15e5', '6e4', DEF)), ranges[f][1]))
res['ranges'] = {str(f): dict(mse=v[0], snr=v[1]) for f, v in ranges.items()}
print('(C) matched learning rates, SNR minus plain MSE:')
for nm, lab in (('snrlr15e5_vs_mselr15e5', '1.5e-4'), ('snrlr6e4_vs_mselr6e4', '6e-4')):
    out = []
    for f in FOLDS:
        b = B(nm, f)['difference']
        out.append('fold %d %+.4f [%+.4f, %+.4f]' % (f, b['diff'], b['ci95'][0], b['ci95'][1]))
        res['matched'].setdefault(lab, {})[str(f)] = dict(diff=b['diff'], ci=b['ci95'])
    print('    lr %s: ' % lab + ' | '.join(out))
p1 = all(r[0] > r[1] for r in ranges.values())
p2 = all(res['main'][str(f)]['ci'][0] > 0 for f in FOLDS)
print('predictions: (1) MSE range > SNR range on every fold: %s | (2) gain over the tuned MSE positive with the interval above 0 on all four folds: %s' % (p1, p2))
reading = 'includes_zero' if 'includes_zero' in robust_flags else ('shrinks' if 'shrinks' in robust_flags else 'robust')
print('(3) reading on the confirmatory folds 2 and 8: %s  (%s)' % (reading, robust_flags))
res['predictions'] = dict(p1=bool(p1), p2=bool(p2), reading=reading, confirmatory=robust_flags)
json.dump(res, open(sys.argv[2], 'w'), indent=1)
