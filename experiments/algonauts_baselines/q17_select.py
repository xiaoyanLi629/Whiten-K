# -*- coding: utf-8 -*-
"""q17_select.py (2026-11-30; pre-specification log): after queue q17a and q17_extra.py stage 1, select the learning rate of every correlation-loss arm by the mean three-seed
ensemble score on the development folds 5 and 7, write gpu3/q17_selected.json and the queue gpu3/queues/q17b.txt (the selected rates on the confirmatory folds 2 and 8)."""
import json
import sys

G = '${PROJECT}/outputs/tournament/co/gpu3'
ARMS = (('corr', '0'), ('corrmse', '0.03'), ('msecorr', '1'))
LRS = (('3e4', '3e-4'), ('1e3', '1e-3'), ('3e3', '3e-3'))
MSE_LRS = ('1e4', '15e5', '3e4', '6e4', '1e3')


def B(name, f):
    return json.load(open('%s/battery/q17_%s_f%d/battery.json' % (G, name, f)))


dev = {}
for arm, _ in ARMS:
    for tag, _lr in LRS:
        dev['%slr%s' % (arm, tag)] = sum(B('%slr%s_vs_mse' % (arm, tag), f)['candidate']['score'] for f in (5, 7)) / 2
for tag in MSE_LRS:
    dev['mselr%s' % tag] = sum(B('snr_vs_mselr%s' % tag, f)['control']['score'] for f in (5, 7)) / 2
sel = {arm: max((t for t, _ in LRS), key=lambda t: dev['%slr%s' % (arm, t)]) for arm, _ in ARMS}
mse_lr = max(MSE_LRS, key=lambda t: dev['mselr%s' % t])
cands = {'mselr%s' % mse_lr: dev['mselr%s' % mse_lr]}
cands.update({'%slr%s' % (a, sel[a]): dev['%slr%s' % (a, sel[a])] for a, _ in ARMS})
best = max(cands, key=cands.get)
out = dict(dev_scores=dev, corr_lr=sel, mse_lr=mse_lr, baseline_candidates=cands, best_baseline=best,
           edge_selected={a: sel[a] in ('3e4', '3e3') for a, _ in ARMS})
json.dump(out, open(G + '/q17_selected.json', 'w'), indent=1)
print(json.dumps(out, indent=1))

T = {}
for line in open(G + '/queues/q11.txt', encoding='utf-8'):
    x = line.rstrip('\n').split('|')
    if len(x) >= 6 and x[0].startswith('ea_mselr6e4K0f'):
        T[(int(x[1]), int(x[2]))] = x
q = []
w = dict(ARMS)
lr_num = dict(LRS)
for f in (2, 8):
    for s in (0, 1, 2):
        for arm, _ in ARMS:
            x = T[(f, s)]
            assert 'BR_METRIC=' in x[3]
            q.append('|'.join(['ea_%slr%sK0f%ds%d' % (arm, sel[arm], f, s), x[1], x[2], 'BR_CORR=%s %s' % (w[arm], x[3]), x[4], '--lr %s --refit-k 0.0' % lr_num[sel[arm]]]))
open(G + '/queues/q17b.txt', 'w', encoding='utf-8').write('\n'.join(q) + '\n')
print(len(q), 'jobs written to q17b')
print(q[0][:220])
