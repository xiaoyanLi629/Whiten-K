# mkjobs.py: writes the job queue files (one shell command per line, each a <= 5 minute run)
import json, os, sys
SIM = '/private/tmp/claude-501/-Users-<user>/2cc37ac9-9790-4d9e-9e36-ef1ca87a6140/scratchpad/theory/sim'
STEEP = {"rho_kind": "knee", "rho_kc": 8.0, "rho_p": 2.0, "rho_min": 0.003, "alpha": 1.5, "beta": 1.0}
W = {
    'P': {},                                                                            # spec-literal: power-law predictability 0.5 -> 0.01, alpha 1, coupled
    'S0': dict(STEEP, couple='rankjit', rj_s=0.0),                                      # steep knee, variance rank = predictability rank
    'S2': dict(STEEP, couple='rankjit', rj_s=2.0),                                      # partially decoupled
    'Sx': dict(STEEP, couple='shuffle'),                                                # fully decoupled
    'T': dict(STEEP, alpha=1.0, couple='rankjit', rj_s=6.0, struct_seed=2002),          # THINGS-like world picked from the random ensemble (E9_w02)
}
LR_EPOCHS = {1e-4: 200, 3e-4: 100, 1e-3: 60, 3e-3: 40}
PACE_EVAL = '1,2,3,4,6,8,10,13,16,20,25,30,40,50,60,80,100,130,160,200'
jobs = []   # (priority, sortkey, cmd)


def add(prio, tag, cfg, seed, n, lr, arms, modes=False, chunk=6, epochs=None, eval_epochs=None):
    epochs = epochs or LR_EPOCHS[lr]
    for ci in range(0, len(arms), chunk):
        sub = arms[ci:ci + chunk]
        out = '%s/out/%s_s%d_n%d_lr%g_c%d.jsonl' % (SIM, tag, seed, n, lr, ci // chunk)
        cmd = ("cd %s && OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 timeout 295 python3 -I code/run_job.py --tag %s --cfg '%s' --seed %d --n %d --epochs %d --lr %g "
               "--arms %s --out %s%s%s >> logs/%s_s%d_n%d_lr%g.log 2>&1") % (
            SIM, tag, json.dumps(cfg), seed, n, epochs, lr, ','.join(sub), out, ' --modes' if modes else '',
            (' --eval-epochs ' + eval_epochs) if eval_epochs else '', tag, seed, n, lr)
        jobs.append((prio, ci // chunk, tag, seed, n, cmd))


PW = ['pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256']
SN = ['snr8', 'snr16', 'snr32', 'snr64', 'snr128']
EX = ['orc8', 'orc32', 'orc128', 'rnd8', 'rnd32', 'rnd128']
which = sys.argv[1]
if which == 'main':
    # E1: K sweep, n = 3000, lr 1e-3, four seeds, per-mode records
    for w in ['P', 'S0', 'S2', 'Sx']:
        for s in range(3):
            add(1, 'E1_' + w, W[w], s, 3000, 1e-3, ['mse'] + PW + SN + (EX if w in ('S2', 'Sx') else []), modes=True)
    # E2: pace at lr 1e-4 (long), per-mode records
    for w in ['S0']:
        for s in range(1):
            add(3, 'E2_' + w, W[w], s, 3000, 1e-4, ['mse', 'pw32', 'pw128', 'pw256', 'snr32', 'snr128'], modes=True, chunk=3, eval_epochs=PACE_EVAL)
    # E9: ensemble of random worlds (random struct seed, coupling, alpha, knee position); one data seed, n = 3000
    rs9 = __import__('numpy').random.RandomState(99)
    for i in range(18):
        kc = [8.0, 20.0][rs9.randint(2)]
        al = [1.0, 1.5][rs9.randint(2)]
        sj = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0][rs9.randint(7)]
        cfg = {"rho_kind": "knee", "rho_kc": kc, "rho_p": 2.0, "rho_min": 0.003, "alpha": al, "beta": 1.0, "couple": "rankjit", "rj_s": sj, "struct_seed": 2000 + i}
        add(2, 'E9_w%02d' % i, cfg, 0, 3000, 1e-3, ['mse', 'pw32', 'pw128', 'snr32', 'snr128'], chunk=5)
elif which == 'extra':
    # E7: negative controls
    EQ = dict(STEEP, rho_kind='const', rho_const=0.2, couple='coupled', alpha=1.0)
    R24 = {"r": 24, "rho_kind": "power", "rho_max": 0.5, "rho_min": 0.05, "alpha": 1.0, "beta": 1.0, "couple": "coupled"}
    for tag, cfg in [('E7_EQ', EQ), ('E7_R24', R24)]:
        for s in range(2):
            add(5, tag, cfg, s, 3000, 1e-3, ['mse'] + PW + SN, chunk=6)
    # longer training (150 epochs) for the slowest whitened arms in two coupled worlds: is the negative gain an artefact of the 60-epoch cap?
    for w in ['S0', 'P']:
        for s in range(2):
            add(5, 'E1L_' + w, W[w], s, 3000, 1e-3, ['mse', 'pw32', 'pw64', 'snr32'], chunk=4, epochs=150)
    add(5, 'E2_EQ', EQ, 0, 3000, 1e-4, ['mse', 'pw32', 'pw128', 'pw256', 'snr32', 'snr128'], modes=True, chunk=3, eval_epochs=PACE_EVAL)
    # flat spectrum (alpha = 0) and further alpha values
    for w in ['S0']:
        for s in range(2):
            add(6, 'E6_%s_a0' % w, dict(W[w], alpha=0.0), s, 3000, 1e-3, ['mse', 'pw8', 'pw32', 'pw128', 'pw256', 'snr32', 'snr128'], chunk=7)
            for al in [0.5, 1.0]:
                add(6, 'E6_%s_a%g' % (w, al), dict(W[w], alpha=al), s, 3000, 1e-3, ['mse', 'pw32', 'pw128', 'snr32'], chunk=4)
if which == 'main':
    for tag, sd in [('J2', 2.0), ('J3', 3.0)]:
        for s in range(3):
            add(2, 'E1_' + tag, dict(STEEP, couple='jitter', jitter_sd=sd), s, 3000, 1e-3, ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256', 'snr32', 'snr128'], chunk=9)
elif which == 'J':
    for tag, sd in [('J2', 2.0), ('J3', 3.0)]:
        for s in range(3):
            add(1, 'E1_' + tag, dict(STEEP, couple='jitter', jitter_sd=sd), s, 3000, 1e-3, ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256', 'snr32', 'snr128'], chunk=9)
elif which in ('scan', 'T'):
    wn = sys.argv[2] if which == 'scan' else 'T'
    if which == 'T':
        for s in range(3):
            add(1, 'E1_T', W['T'], s, 3000, 1e-3, ['mse'] + PW + SN + EX, modes=True)
    cfgw = W[wn] if wn in W else dict(STEEP, couple='jitter', jitter_sd=float(wn[1:]))
    for n in [750, 1500, 6000]:
        for s in range(3):
            add(1, 'E3_' + wn, cfgw, s, n, 1e-3, ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256', 'snr32', 'snr128'], chunk=(9 if n < 6000 else 5))
    for nm in [0.5, 2.0]:
        for s in range(3):
            add(2, 'E4_%s_m%g' % (wn, nm), dict(cfgw, noise_mult=nm), s, 3000, 1e-3, ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256', 'snr32'], chunk=8)
    for lr in [3e-4, 3e-3]:
        for s in range(2):
            add(3, 'E5_' + wn, cfgw, s, 3000, lr, ['mse', 'pw32', 'pw128', 'snr32', 'snr128'], chunk=5)
    for al in [0.0, 0.5, 1.0]:
        for s in range(2):
            add(4, 'E6_%s_a%g' % (wn, al), dict(cfgw, alpha=al), s, 3000, 1e-3, ['mse', 'pw8', 'pw32', 'pw128', 'snr32'], chunk=5)
    add(5, 'E2_' + wn, cfgw, 0, 3000, 1e-4, ['mse', 'pw32', 'pw128', 'pw256', 'snr32', 'snr128'], modes=True, chunk=3, eval_epochs=PACE_EVAL)
elif which == 'noise':
    for nm in [0.5, 2.0]:
        for s in range(3):
            add(8, 'E4_Sx_m%g' % nm, dict(W['Sx'], noise_mult=nm), s, 3000, 1e-3, ['mse', 'pw8', 'pw16', 'pw32', 'pw64', 'pw128', 'pw256'], chunk=7)
jobs.sort(key=lambda j: (j[0], j[1], j[2], j[3], j[4]))
with open('%s/code/jobs_%s.txt' % (SIM, which), 'w') as f:
    for j in jobs:
        f.write(j[5] + '\n')
print(which, len(jobs), 'jobs')
