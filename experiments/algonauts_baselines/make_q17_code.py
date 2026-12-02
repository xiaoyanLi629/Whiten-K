# -*- coding: utf-8 -*-
# make_q17_code.py: creates the q17 variants of the stage-2 training code next to the originals (the originals are not modified):
#   scripts/omni/br_train_w7_q17.py   = br_train_w7.py + BR_METRIC=pwf:K (full-width head, per-subject PCA-whitened top-K loss) + BR_CORR=w (loss = correlation loss + w * MSE)
#   scripts/omni/br_train_m10_q17.py  = br_train_m10.py importing the variant above
#   gpu3/br_train_tst_q17.py          = br_train_tst2.py importing the variants
#   gpu3/run_jobs_q17.sh              = run_jobs.sh calling it, with BR_CORR reset per job
P = '${PROJECT}'
S, G = P + '/scripts/omni', P + '/outputs/tournament/co/gpu3'


def make(src, dst, reps):
    t = open(src, encoding='utf-8').read()
    for a, b, n in reps:
        assert t.count(a) == n, (src, a[:70], t.count(a), n)
        t = t.replace(a, b)
    open(dst, 'w', encoding='utf-8').write(t)
    print('written', dst)


make(S + '/br_train_w7.py', S + '/br_train_w7_q17.py', [
    ("LAT, LATW, LATMIX, MAINW, METRIC = E('BR_LAT', ''), E('BR_LATW', 'var'), float(E('BR_LATMIX', 0)), float(E('BR_MAINW', 1)), E('BR_METRIC', '')",
     "LAT, LATW, LATMIX, MAINW, METRIC = E('BR_LAT', ''), E('BR_LATW', 'var'), float(E('BR_LATMIX', 0)), float(E('BR_MAINW', 1)), E('BR_METRIC', '')\nCORR = E('BR_CORR', '')   # q17: '' = off; a number w = loss is the correlation loss of train_tribe plus w times the MSE", 1),
    ("    if METRIC:\n        mt = np.load(ARCH / 'xsub' / f'metric_f{fb}.npy', allow_pickle=True).item()",
     "    if METRIC.startswith('pwf'):                                      # q17: full-width head, per-subject PCA-whitened top-K directions of the training targets\n"
     "        K = int(METRIC.split(':')[1])\n        mom = brain_moments(data, train_keys)\n        Cs, N = mom[1], mom[2]\n        Mx = []\n        for i in range(S):\n"
     "            Qk = torch.linalg.eigh(Cs[i])[1][:, -K:].contiguous()\n            sdk = (torch.einsum('ok,op,pk->k', Qk, Cs[i], Qk) / N[i]).clamp_min(1e-8).sqrt()\n            Mx.append((Qk / sdk).float())\n"
     "        dd = torch.einsum('ok,op,pk->k', Mx[0].double(), Cs[0], Mx[0].double()) / N[0]\n        assert float((dd - 1).abs().max()) < 1e-3, float((dd - 1).abs().max())\n"
     "        CUR['metric'] = torch.stack(Mx).to(T.DEV)\n        print(f'BR_METRIC {METRIC}: full-width PCA-whitened metric {tuple(CUR[\"metric\"].shape)}, basis from {len(train_keys)} training runs', flush=True)\n"
     "    elif METRIC:\n        mt = np.load(ARCH / 'xsub' / f'metric_f{fb}.npy', allow_pickle=True).item()", 1),
    ("            loss = MAINW * (per * mk).sum() / mk.sum().clamp_min(1)\n",
     "            loss = MAINW * (per * mk).sum() / mk.sum().clamp_min(1)\n"
     "            if CORR != '':                                            # q17: correlation loss + w * (plain MSE)\n"
     "                assert Mx is None and gU is None and pw is None and latB is None and PW == ''\n"
     "                loss = T.corr_loss(err + y, y, mk) + float(CORR) * loss\n", 1),
])
make(S + '/br_train_m10.py', S + '/br_train_m10_q17.py', [('import br_train_w7 as W', 'import br_train_w7_q17 as W', 1)])
make(G + '/br_train_tst2.py', G + '/br_train_tst_q17.py', [('    import br_train_m10 as M\n', '    import br_train_m10_q17 as M\n', 1), ('    import br_train_w7 as W\n', '    import br_train_w7_q17 as W\n', 1)])
make(G + '/run_jobs.sh', G + '/run_jobs_q17.sh', [('$PY $D/br_train_tst2.py cvfull', '$PY $D/br_train_tst_q17.py cvfull', 1), ('BR_METRIC=snr:128 BR_LAT=', 'BR_METRIC=snr:128 BR_CORR= BR_LAT=', 1)])
