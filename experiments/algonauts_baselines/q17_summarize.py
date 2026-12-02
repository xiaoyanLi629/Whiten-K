# -*- coding: utf-8 -*-
"""q17_summarize.py (2026-11-30): reads the battery comparisons of q17 (q17_extra.py stages 1, 2, r, e) and applies the reading rules of the pre-specification log,
written before any q17 job: the best baseline is the configuration with the highest mean three-seed ensemble score on the development folds 5 and 7 among plain MSE at its best learning rate
(1e-4, 1.5e-4, 3e-4, 6e-4, 1e-3) and the three correlation-loss arms at their selected rates; the main comparison is SNR-128 (1e-3) minus that baseline; on the confirmatory folds 2 and 8:
gain >= +0.005 with the interval above 0 -> 'beats_metric_matched_losses'; 0 to +0.005 with the interval above 0 -> 'shrinks_but_positive'; otherwise 'correlation_loss_equal_or_better'.
usage: python3 -I q17_summarize.py Q17_DIR OUT.json      (Q17_DIR holds battery/ and q17_selected.json)"""
import json
import sys

D, OUT = sys.argv[1], sys.argv[2]
FOLDS, DEVF, CONF = (5, 7, 2, 8), (5, 7), (2, 8)
MSE_LRS = [('1e4', '1e-4'), ('15e5', '1.5e-4'), ('3e4', '3e-4'), ('6e4', '6e-4'), ('1e3', '1e-3')]
ARMS = ('corr', 'corrmse', 'msecorr')
sel = json.load(open(D + '/q17_selected.json'))


def B(name, f):
    return json.load(open('%s/battery/q17_%s_f%d/battery.json' % (D, name, f)))


def d(name, f):
    x = B(name, f)['difference']
    return dict(diff=x['diff'], ci=x['ci95'])


score = {}
for tag, _ in MSE_LRS:
    score['mselr%s' % tag] = {f: B('snr_vs_mselr%s' % tag, f)['control']['score'] for f in FOLDS}
for tag in ('15e5', '3e4', '6e4'):
    score['snrlr%s' % tag] = {f: B('snrlr%s_vs_mselr%s' % (tag, tag), f)['candidate']['score'] for f in FOLDS}
score['snr'] = {f: B('snr_vs_mse', f)['candidate']['score'] for f in FOLDS}
score['pw'] = {f: B('pw_vs_mse', f)['candidate']['score'] for f in FOLDS}
score['pwf'] = {f: B('pwf_vs_mse', f)['candidate']['score'] for f in FOLDS}
for a in ARMS:
    score[a] = {f: B('snr_vs_%s' % a, f)['control']['score'] for f in FOLDS}
    for f in DEVF:                                    # the stage-2 run of the selected rate must be the stage-1 run used for the selection
        assert abs(score[a][f] - B('%slr%s_vs_mse' % (a, sel['corr_lr'][a]), f)['candidate']['score']) < 1e-9, (a, f)
dev = lambda k: sum(score[k][f] for f in DEVF) / 2
mse_best = max((t for t, _ in MSE_LRS), key=lambda t: dev('mselr%s' % t))
assert mse_best == sel['mse_lr']
cands = ['mselr%s' % mse_best] + list(ARMS)
best = max(cands, key=dev)
res = dict(score={k: {str(f): v for f, v in s.items()} for k, s in score.items()}, dev_score={k: dev(k) for k in score}, corr_lr=sel['corr_lr'], mse_lr=mse_best, best_baseline=best,
           baseline_candidates={k: dev(k) for k in cands})
res['snr_minus_mse_at_lr'] = {t: {str(f): d('snr_vs_mselr%s' % t, f) for f in FOLDS} for t, _ in MSE_LRS}
res['matched'] = {t: {str(f): d('snrlr%s_vs_mselr%s' % (t, t), f) for f in FOLDS} for t in ('15e5', '3e4', '6e4')}
res['snr_minus_corrarm'] = {a: {str(f): d('snr_vs_%s' % a, f) for f in FOLDS} for a in ARMS}
res['corrarm_minus_mse'] = {a: {str(f): d('%s_vs_mse' % a, f) for f in FOLDS} for a in ARMS}
res['pwf'] = {n: {str(f): d(n, f) for f in FOLDS} for n in ('pwf_vs_mse', 'pwf_vs_pw', 'pwf_vs_snr')}
res['pw_minus_mse'] = {str(f): d('pw_vs_mse', f) for f in FOLDS}
res['snr_minus_mse'] = {str(f): d('snr_vs_mse', f) for f in FOLDS}
main = res['snr_minus_corrarm'][best] if best in ARMS else res['snr_minus_mse_at_lr'][mse_best]
res['main'] = {str(f): dict(main[str(f)], baseline_score=score[best][f], snr=score['snr'][f]) for f in FOLDS}
flags = []
for f in CONF:
    m = res['main'][str(f)]
    flags.append('beats_metric_matched_losses' if (m['diff'] >= 0.005 and m['ci'][0] > 0) else ('shrinks_but_positive' if m['ci'][0] > 0 else 'correlation_loss_equal_or_better'))
order = ['correlation_loss_equal_or_better', 'shrinks_but_positive', 'beats_metric_matched_losses']
res['reading'] = min(flags, key=order.index)
res['confirmatory_flags'] = flags
json.dump(res, open(OUT, 'w'), indent=1)
print('dev-fold scores: ' + '  '.join('%s %.4f' % (k, dev(k)) for k in sorted(score, key=dev, reverse=True)))
print('selected: mse lr %s, correlation-loss rates %s; best baseline %s' % (mse_best, sel['corr_lr'], best))
for k in ['mselr%s' % mse_best] + list(ARMS) + ['pw', 'pwf', 'snr']:
    print('  %-10s ' % k + ' '.join('f%d %.4f' % (f, score[k][f]) for f in FOLDS))
for f in FOLDS:
    m = res['main'][str(f)]
    print('  fold %d: SNR-128 minus %s %+.4f [%+.4f, %+.4f]' % (f, best, m['diff'], *m['ci']))
for n, v in list(res['snr_minus_corrarm'].items()) + list(res['pwf'].items()):
    print('  %-16s ' % n + ' | '.join('f%s %+.4f [%+.4f,%+.4f]' % (f, x['diff'], *x['ci']) for f, x in v.items()))
print('reading on folds 2 and 8: %s %s' % (res['reading'], flags))
