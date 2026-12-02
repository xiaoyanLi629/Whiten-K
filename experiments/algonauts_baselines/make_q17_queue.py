# -*- coding: utf-8 -*-
# make_q17_queue.py: writes gpu3/queues/q17a.txt (pre-registered in pre-specification log): regression job, full-width PCA-whitened PW-128, true 3e-4 MSE and SNR, and the correlation-loss family on the development folds.
G = '${PROJECT}/outputs/tournament/co/gpu3'
T = {}
for l in open(G + '/queues/q11.txt', encoding='utf-8'):
    f = l.rstrip('\n').split('|')
    if len(f) < 6:
        continue
    for pre, key in (('ea_mselr6e4K0', 'mse'), ('ea_snrlr15e5K0', 'snr')):
        if f[0].startswith(pre + 'f'):
            T[(key, int(f[1]), int(f[2]))] = f
assert len(T) == 24, len(T)


def line(tag, tmpl, env_add='', metric=None, extra='--refit-k 0.0'):
    f = list(T[tmpl])
    env = f[3]
    if metric is not None:
        assert 'BR_METRIC=' in env
        env = env.replace('BR_METRIC=', 'BR_METRIC=' + metric, 1)
    if env_add:
        env = env_add + ' ' + env
    return '|'.join([tag, f[1], f[2], env, f[4], extra])


out = [line('q17reg_mseK0f5s0', ('mse', 5, 0))]
for f in (5, 7, 2, 8):
    for s in (0, 1, 2):
        out.append(line('ea_pwf128K0f%ds%d' % (f, s), ('mse', f, s), metric='pwf:128'))
        out.append(line('ea_mselr3e4K0f%ds%d' % (f, s), ('mse', f, s), extra='--lr 3e-4 --refit-k 0.0'))
        out.append(line('ea_snrlr3e4K0f%ds%d' % (f, s), ('snr', f, s), extra='--lr 3e-4 --refit-k 0.0'))
for lrt, lr in (('1e3', '1e-3'), ('3e4', '3e-4'), ('3e3', '3e-3')):
    for f in (5, 7):
        for s in (0, 1, 2):
            for arm, w in (('corr', '0'), ('corrmse', '0.03'), ('msecorr', '1')):
                out.append(line('ea_%slr%sK0f%ds%d' % (arm, lrt, f, s), ('mse', f, s), env_add='BR_CORR=%s' % w, extra='--lr %s --refit-k 0.0' % lr))
open(G + '/queues/q17a.txt', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
print(len(out), 'jobs')
for l in (out[0], out[1], out[3], out[37]):
    print(l)
