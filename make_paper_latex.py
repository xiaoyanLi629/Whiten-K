# -*- coding: utf-8 -*-
"""make_paper_latex.py (2026-11-30): writes the LaTeX tables of the paper (main/gen/tab_*.tex) from the primary result files; every number is read, none typed.
Table main: gain of the whitened top-K losses over plain MSE on the three settings (point estimate, 95% cluster-bootstrap interval, percent of the MSE score)."""
import json
import os

POS = os.environ.get('RESULTS_DIR', 'results')                 # folder with the result files
OUT = os.environ.get('GEN_DIR', 'gen')                         # where the macros and tables are written
os.makedirs(OUT, exist_ok=True)


def L(p):
    return json.load(open(POS + '/' + p))


def sg(x):
    return ('%+.4f' % x).replace('-', '\\ensuremath{-}')


def ci(c):
    return '[%s, %s]' % (sg(c[0]), sg(c[1]))


def pct(x):
    return ('%.1f' % x).replace('-', '\\ensuremath{-}')


rows = []
# ---- Algonauts 2025: per fold, SNR-128 and PW-256 against MSE (q4a, q5); percent of the MSE control score of the same comparison
FOLDS = [(5, 'S6'), (7, 'films A'), (2, 'S3'), (8, 'films B')]
alg = []
for f, nm in FOLDS:
    a = L('q4a/snr12_vs_mse12_f%d.json' % f)
    b = L('q5/q5_pwk256_vs_mse_f%d.json' % f)
    alg.append((f, nm, a['difference']['diff'], a['difference']['ci95'], 100 * a['difference']['diff'] / a['control']['score'],
                b['difference']['diff'], b['difference']['ci95'], 100 * b['difference']['diff'] / b['control']['score']))

th = L('things/q7/q7_result_all.json')
pe = L('perturb/q8/q8_result_all.json')


def line(label, c, mse):
    return '%s & %s & %s & %s \\\\' % (label, sg(c['diff']), ci(c['ci']), pct(100 * c['diff'] / mse))


tex = []
tex.append('\\begin{table*}[t]')
tex.append('\\caption{\\textbf{Gain of equal-weight whitened top-$K$ losses over plain \\mse{}} in mean held-out correlation, with the 95\\% cluster-bootstrap interval and the gain as a percentage of the \\mse{} score. Algonauts 2025: three-seed ensembles of the final recipe on four held-out folds (\\snr{} with the full-width head, \\pw{} with a $K$-wide head on the standardised principal coordinates; S6 and films A were used for development; S3 and films B were not used for any choice). THINGS and Perturb-seq: 40 cells each (two inputs $\\times$ four units $\\times$ five folds), three seeds; \\pw-cv and \\snr-cv choose $K$ on inner validation data. Other learning rates and further arms are in \\cref{app:tables}.}')
tex.append('\\label{tab:main}')
tex.append('\\centering\\small')
tex.append('\\begin{tabular}{llccc}')
tex.append('\\toprule')
tex.append('Setting & Arm minus \\mse{} & $\\Delta r$ & 95\\% interval & \\% of \\mse{} \\\\')
tex.append('\\midrule')
tex.append('\\multicolumn{5}{l}{\\textit{Algonauts 2025 (four folds; \\mse{} score %s / %s / %s / %s)}} \\\\' % tuple('%.3f' % L('q4a/snr12_vs_mse12_f%d.json' % f)['control']['score'] for f, _ in FOLDS))
for f, nm, d1, c1, p1, d2, c2, p2 in alg:
    tex.append('fold %d (%s) & \\snr-128 & %s & %s & %s \\\\' % (f, nm, sg(d1), ci(c1), pct(p1)))
for f, nm, d1, c1, p1, d2, c2, p2 in alg:
    tex.append('fold %d (%s) & \\pw-256 & %s & %s & %s \\\\' % (f, nm, sg(d2), ci(c2), pct(p2)))
tex.append('\\midrule')
tex.append('\\multicolumn{5}{l}{\\textit{CNeuroMod-THINGS (\\mse{} score %.4f)}} \\\\' % th['pooled']['mse']['r_primary'])
for arm, nm in (('pw32', '\\pw-32'), ('pw128', '\\pw-128'), ('snr128', '\\snr-128'), ('pw_cv', '\\pw-cv')):
    tex.append(line('pooled & ' + nm, th['contrasts']['%s - mse' % arm], th['pooled']['mse']['r_primary']))
tex.append('\\midrule')
tex.append('\\multicolumn{5}{l}{\\textit{Perturb-seq (\\mse{} score %.4f)}} \\\\' % pe['pooled']['mse']['r_primary'])
for arm, nm in (('pw16', '\\pw-16'), ('pw64', '\\pw-64'), ('pw128', '\\pw-128'), ('pw_cv', '\\pw-cv'), ('snr_cv', '\\snr-cv')):
    tex.append(line('pooled & ' + nm, pe['contrasts']['%s - mse' % arm], pe['pooled']['mse']['r_primary']))
tex.append('\\bottomrule')
tex.append('\\end{tabular}')
tex.append('\\end{table*}')
open(OUT + '/tab_main.tex', 'w', encoding='utf-8').write('\n'.join(tex) + '\n')
print('tab_main.tex written;', len(tex), 'lines')
print('\n'.join(tex[:12]))


# =========================================================== appendix tables (tab_app.tex)
app = []
# ---- A1: SNR-128 (12 epochs) minus plain MSE trained for 12, 9 and 6 epochs, per fold (q4a)
app.append('\\begin{table}[h]')
app.append('\\caption{\\textbf{Algonauts 2025: the gain does not depend on how long \\mse{} is trained.} \\snr-128 (12 epochs) minus plain \\mse{} trained for 12, 9 or 6 epochs; difference in mean correlation with the 95\\% interval (paired cluster bootstrap, 2000 resamples).}')
app.append('\\label{tab:alg_epochs}')
app.append('\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}')
app.append('\\begin{tabular}{lcccc}')
app.append('\\toprule')
app.append('\\mse{} epochs & fold 5 & fold 7 & fold 2 & fold 8 \\\\')
app.append('\\midrule')
for ep in (12, 9, 6):
    cells = []
    for f, _ in FOLDS:
        d = L('q4a/snr12_vs_mse%d_f%d.json' % (ep, f))['difference']
        cells.append('%s %s' % (sg(d['diff']), ci(d['ci95'])))
    app.append('%d & %s \\\\' % (ep, ' & '.join(cells)))
app.append('\\bottomrule')
app.append('\\end{tabular}')
app.append('\\end{table}')


def arm_table(caption, label, path, arms, scale_name):
    j = L(path)
    mse = j['pooled']['mse']['r_primary']
    out = ['\\begin{table}[h]', '\\caption{%s}' % caption, '\\label{%s}' % label, '\\centering\\small', '\\begin{tabular}{lcc}', '\\toprule',
           'Arm & score & minus \\mse{} [95\\% interval] \\\\', '\\midrule', '\\mse{} & %.4f & \\\\' % mse]
    for arm, nm in arms:
        if arm not in j['pooled']:
            continue
        c = j['contrasts'].get('%s - mse' % arm)
        out.append('%s & %.4f & %s %s \\\\' % (nm, j['pooled'][arm]['r_primary'], sg(c['diff']), ci(c['ci'])))
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return out


TH_ARMS = [('pw8', '\\pw-8'), ('pw16', '\\pw-16'), ('pw32', '\\pw-32'), ('pw64', '\\pw-64'), ('pw128', '\\pw-128'), ('pw256', '\\pw-256'), ('pw_cv', '\\pw-cv'),
           ('snr16', '\\snr-16'), ('snr32', '\\snr-32'), ('snr128', '\\snr-128'), ('snr_cv', '\\snr-cv')]
PE_ARMS = [('pw8', '\\pw-8'), ('pw16', '\\pw-16'), ('pw32', '\\pw-32'), ('pw64', '\\pw-64'), ('pw128', '\\pw-128'), ('pw_cv', '\\pw-cv'),
           ('snr8', '\\snr-8'), ('snr16', '\\snr-16'), ('snr32', '\\snr-32'), ('snr64', '\\snr-64'), ('snr_cv', '\\snr-cv')]
app += arm_table('\\textbf{THINGS, main learning rates} (CLIP-L $10^{-4}$, DINOv2-L $10^{-5}$): pooled score of each arm and its difference from \\mse{}; 40 cells.', 'tab:things_main', 'things/q7/q7_result_all.json', TH_ARMS, 'things')
app += arm_table('\\textbf{THINGS, other learning rates} (CLIP-L $10^{-3}$, DINOv2-L $3\\times10^{-5}$). \\mse{} is worse than at the main rates, most whitened arms are not.', 'tab:things_alt', 'things/q7/q7_alt_result_all.json', TH_ARMS, 'things')
app += arm_table('\\textbf{Perturb-seq, main learning rates} (ESM-2 $10^{-3}$, GenePT $3\\times10^{-4}$); 40 cells.', 'tab:pert_main', 'perturb/q8/q8_result_all.json', PE_ARMS, 'pert')
app += arm_table('\\textbf{Perturb-seq, GenePT at $10^{-3}$} (ESM-2 as in the main setting).', 'tab:pert_alt', 'perturb/q8/q8_alt_result_all.json', PE_ARMS, 'pert')
app += arm_table('\\textbf{Perturb-seq, both inputs at $10^{-4}$.} The epoch grid ends at 100, which truncates many runs at this rate (\\cref{app:initial}).', 'tab:pert_lo', 'perturb/q8/q8_alt_lo_result_all.json', PE_ARMS, 'pert')
open(OUT + '/tab_app.tex', 'w', encoding='utf-8').write('\n'.join(app) + '\n')
print('tab_app.tex written;', len(app), 'lines')


# =========================================================== appendix: Algonauts K sweep (tab_alg_K.tex), direct comparison files only (q4a, q5)
ak = ['\\begin{table*}[t]', '\\caption{\\textbf{Algonauts 2025: gain over plain \\mse{} as a function of $K$}, per fold, with the 95\\% paired cluster-bootstrap interval (three-seed ensembles, 12 epochs).}',
      '\\label{tab:alg_K}', '\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}', '\\begin{tabular}{llcccc}', '\\toprule', 'Basis & $K$ & fold 5 & fold 7 & fold 2 & fold 8 \\\\', '\\midrule']
for fam, nm in (('pw', '\\pw'), ('snr', '\\snr')):
    for K in (32, 64, 128, 256, 512):
        cells = []
        for f in (5, 7, 2, 8):
            p = 'q4a/snr12_vs_mse12_f%d.json' % f if (fam == 'snr' and K == 128) else ('q17/battery/q17_pw_vs_mse_f%d/battery.json' % f if (fam == 'pw' and K == 128) else 'q5/q5_%sk%d_vs_mse_f%d.json' % (fam, K, f))
            d = L(p)['difference']
            cells.append('%s %s' % (sg(d['diff']), ci(d['ci95'])))
        ak.append('%s & %d & %s \\\\' % (nm, K, ' & '.join(cells)))
    if fam == 'pw':
        ak.append('\\midrule')
ak += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(OUT + '/tab_alg_K.tex', 'w', encoding='utf-8').write('\n'.join(ak) + '\n')
print('tab_alg_K.tex written;', len(ak), 'lines')


# =========================================================== appendix: training-set size (tab_nfrac.tex), from the merged analysis perturb/q10/q10_result.json
q10 = L('perturb/q10/q10_result.json')
nt = []
for ds, title, lab in (('things', 'THINGS', 'tab:nfrac_things'), ('perturb', 'Perturb-seq', 'tab:nfrac_pert')):
    r = q10[ds]
    nt += ['\\begin{table}[h]', '\\caption{\\textbf{%s, training-set size.} Gain of \\pw-$K$ over \\mse{} (mean correlation, 95\\%% cluster-bootstrap interval) with a quarter, half and all of the training rows; 40 cells, three seeds. The \\mse{} scores are %s.}' % (title, ', '.join('%.4f' % r['score'][f]['mse'] for f in ('f25', 'f50', 'f100'))),
           '\\label{%s}' % lab, '\\centering\\small', '\\begin{tabular}{lccc}', '\\toprule', '$K$ & $n/4$ & $n/2$ & $n$ \\\\', '\\midrule']
    for K in r['K']:
        cells = []
        for f in ('f25', 'f50', 'f100'):
            g = r['gain'][f][str(K)]
            cells.append('%s %s' % (sg(g['g']), ci(g['ci'])))
        nt.append('%d & %s \\\\' % (K, ' & '.join(cells)))
    nt += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(OUT + '/tab_nfrac.tex', 'w', encoding='utf-8').write('\n'.join(nt) + '\n')
print('tab_nfrac.tex written;', len(nt), 'lines')


# =========================================================== appendix: Algonauts learning-rate control (tab_alg_lr.tex), from the q11 battery comparisons
if os.path.exists(POS + '/q11/q11_summary.json'):
    LRS = [('1e4', '1\\times10^{-4}'), ('15e5', '1.5\\times10^{-4}'), ('6e4', '6\\times10^{-4}'), ('1e3', '10^{-3}')]      # the default of the recipe is 1e-3
    q = ['\\begin{table*}[t]', '\\caption{\\textbf{Algonauts 2025: plain \\mse{} retuned over the learning rate.} Top: three-seed ensemble score of \\mse{} at each peak learning rate (12 epochs). Middle: \\snr-128 at the default $10^{-3}$ minus \\mse{} at each rate. Bottom: \\snr-128 minus \\mse{} at matched rates. Differences with the 95\\% paired cluster-bootstrap interval (2000 resamples). Folds 5 and 7 were used to develop the recipe; the rate of the tuned \\mse{} was chosen on them.}',
         '\\label{tab:alg_lr}', '\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}', '\\begin{tabular}{lcccc}', '\\toprule', 'Learning rate & fold 5 & fold 7 & fold 2 & fold 8 \\\\', '\\midrule', '\\multicolumn{5}{l}{\\textit{\\mse{} score}} \\\\']
    for tag, lab in LRS:
        q.append('$%s$ & %s \\\\' % (lab, ' & '.join('%.4f' % L('q11/battery/q11_snr_vs_mse_lr%s_f%d/battery.json' % (tag, f))['control']['score'] for f in (5, 7, 2, 8))))
    q += ['\\midrule', '\\multicolumn{5}{l}{\\textit{\\snr-128 at $10^{-3}$ minus \\mse{} at the rate}} \\\\']
    for tag, lab in LRS:
        cells = []
        for f in (5, 7, 2, 8):
            d = L('q11/battery/q11_snr_vs_mse_lr%s_f%d/battery.json' % (tag, f))['difference']
            cells.append('%s %s' % (sg(d['diff']), ci(d['ci95'])))
        q.append('$%s$ & %s \\\\' % (lab, ' & '.join(cells)))
    q += ['\\midrule', '\\multicolumn{5}{l}{\\textit{Matched rates: \\snr-128 minus \\mse{}}} \\\\']
    for tag, lab in (('15e5', '1.5\\times10^{-4}'), ('6e4', '6\\times10^{-4}')):
        cells = []
        for f in (5, 7, 2, 8):
            d = L('q11/battery/q11_snrlr%s_vs_mselr%s_f%d/battery.json' % (tag, tag, f))['difference']
            cells.append('%s %s' % (sg(d['diff']), ci(d['ci95'])))
        q.append('$%s$ & %s \\\\' % (lab, ' & '.join(cells)))
    q += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    open(OUT + '/tab_alg_lr.tex', 'w', encoding='utf-8').write('\n'.join(q) + '\n')
    print('tab_alg_lr.tex written;', len(q), 'lines')


# =========================================================== appendix: dose-response of the block-wise rank shuffle (tab_dose.tex), from perturb/q15/q15_result.json
if os.path.exists(POS + '/perturb/q15/q15_result.json'):
    qd = L('perturb/q15/q15_result.json')
    dt = []
    for ds, title, lab in (('perturb', 'Perturb-seq', 'tab:dose'), ('things', 'THINGS', 'tab:dose_things')):
        r = qd[ds]
        Ks = r['K']
        dt += ['\\begin{table*}[t]', '\\caption{\\textbf{%s: block-wise rank shuffle.} Mean correlation of \\mse{} and the gain of \\pw-$K$ over \\mse{} ($^{*}$: the 95\\%% cluster-bootstrap interval excludes zero) when the first 128 principal scores are permuted among the variance ranks within blocks of size $B$; $B=1$ is the original task, $B=128$ the full permutation; 40 cells, three seeds.}' % title,
               '\\label{%s}' % lab, '\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}', '\\begin{tabular}{l%s}' % ('c' * len(r['doses'])), '\\toprule', ' & %s \\\\' % ' & '.join('$B=%d$' % b for b in r['doses']), '\\midrule',
               '\\mse{} score & %s \\\\' % ' & '.join('%.4f' % r['mse_score'][str(b)] for b in r['doses']), '\\midrule']
        for K in Ks:
            dt.append('\\pw-%d & %s \\\\' % (K, ' & '.join(sg(r['gain'][str(b)][str(K)]['g']) + ('$^{*}$' if (r['gain'][str(b)][str(K)]['ci'][0] > 0 or r['gain'][str(b)][str(K)]['ci'][1] < 0) else '') for b in r['doses'])))
        dt += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    open(OUT + '/tab_dose.tex', 'w', encoding='utf-8').write('\n'.join(dt) + '\n')
    print('tab_dose.tex written;', len(dt), 'lines')


# =========================================================== appendix: Algonauts controls of the loss (tab_alg_ctl.tex): subspace without whitening, noise whitening, recalibration, resampling by episode
FA = (5, 7, 2, 8)


def cell(p):
    if not os.path.exists(POS + '/' + p):
        return '--'
    d = L(p)['difference']
    return '%s %s' % (sg(d['diff']), ci(d['ci95']))


ac = ['\\begin{table*}[t]', '\\caption{\\textbf{Algonauts 2025: controls of the loss}, per fold; difference in mean correlation with the 95\\% paired cluster-bootstrap interval (three-seed ensembles, 2000 resamples; 12 epochs unless stated; \\pw-128 uses the $K$-wide head). '
      '\\mse{}-128: \\mse{} restricted to the 128 leading principal components without whitening ($K$-wide head); GLS: all outputs whitened by the cross-subject residual covariance; recalibrated: one gain per variance-rank band and subject fitted on folds 5 and 7 (where it is therefore in-sample) and applied in each fold; episodes: Friends folds resampled by whole episodes instead of half episodes. -- not run.}',
      '\\label{tab:alg_ctl}', '\\centering\\scriptsize\\setlength{\\tabcolsep}{1.5pt}', '\\begin{tabular}{lcccc}', '\\toprule', 'Contrast & fold 5 & fold 7 & fold 2 & fold 8 \\\\', '\\midrule']
for lab, pat in (('\\mse{}-128 $-$ \\mse{}', 'ctl/ctl_pca128_vs_mse_f%d.json'), ('GLS $-$ \\mse{}', 'ctl/ctl_gls_vs_mse_f%d.json'),
                 ('recalibrated \\mse{} $-$ \\mse{}', 'q17/battery/q17_recalmse_vs_mse_f%d/battery.json'), ('\\snr-128 $-$ recalibrated \\mse{}', 'q17/battery/q17_snr_vs_recalmse_f%d/battery.json'),
                 ('recalibrated \\snr-128 $-$ \\snr-128', 'q17/battery/q17_recalsnr_vs_snr_f%d/battery.json'),
                 ('\\snr-128 $-$ \\mse{}, episodes', 'q17/battery/q17_ep_snr_vs_mse_f%d/battery.json'), ('\\pw-128 $-$ \\mse{}, episodes', 'q17/battery/q17_ep_pw_vs_mse_f%d/battery.json')):
    ac.append('%s & %s \\\\' % (lab, ' & '.join(cell(pat % f) for f in FA)))
ac.append('\\midrule')
for E, pat in ((12, 'q4a/snr12_vs_pw12_f%d.json'), (15, 'q4b/snr15_vs_pw15_f%d.json'), (18, 'q4b/snr18_vs_pw18_f%d.json')):
    ac.append('\\snr-128 $-$ \\pw-128, %d epochs & %s \\\\' % (E, ' & '.join(cell(pat % f) for f in FA)))
ac += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(OUT + '/tab_alg_ctl.tex', 'w', encoding='utf-8').write('\n'.join(ac) + '\n')
print('tab_alg_ctl.tex written;', len(ac), 'lines')


# =========================================================== appendix: whitened-output head (tab_wo.tex) and the 400-epoch extension (tab_ext.tex)
def star(e, key):
    return '%s%s' % (sg(e[key]), '$^{*}$' if e['ci'][0] > 0 or e['ci'][1] < 0 else '')


q13r = L('perturb/q13/q13_result.json')
wt = []
for ds, title in (('things', 'THINGS'), ('perturb', 'Perturb-seq')):
    Ks = q13r[ds]['K']
    wt += ['\\begin{table*}[h]', '\\caption{\\textbf{%s: whitened-output head.} Gain over \\mse{} of \\pw-$K$ (loss on the full-width head) and of a head that predicts the $K$ whitened coordinates, and their difference ($^{*}$: 95\\%% cluster-bootstrap interval excludes zero). Settings: main, other (\\emph{alt}) and lower (\\emph{lo}) learning rates.}' % title,
           '\\label{tab:wo_%s}' % ds, '\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{ll%s}' % ('c' * len(Ks)), '\\toprule', 'Setting & Contrast & %s \\\\' % ' & '.join('$K=%d$' % K for K in Ks), '\\midrule']
    for st, v in q13r[ds]['settings'].items():
        wt.append('%s & \\pw{} $-$ \\mse{} & %s \\\\' % (st, ' & '.join(star(v['gain_pw'][str(K)], 'g') for K in Ks)))
        wt.append(' & $K$-output $-$ \\mse{} & %s \\\\' % ' & '.join(star(v['gain_wo'][str(K)], 'g') for K in Ks))
        wt.append(' & $K$-output $-$ \\pw{} & %s \\\\' % ' & '.join(star(v['wo_minus_pw'][str(K)], 'd') for K in Ks))
    wt += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(OUT + '/tab_wo.tex', 'w', encoding='utf-8').write('\n'.join(wt) + '\n')
print('tab_wo.tex written;', len(wt), 'lines')

q12r = L('perturb/q12/q12_result.json')
ex = ['\\begin{table}[h]', '\\caption{\\textbf{Perturb-seq: epoch grid extended from 100 to 400.} Gain over \\mse{} with the original and the extended grid ($^{*}$: 95\\% cluster-bootstrap interval excludes zero), and the share of runs that end at the cap of the extended grid.}',
      '\\label{tab:ext}', '\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{llccc}', '\\toprule', 'Rates & Arm & 100 epochs & 400 epochs & at cap \\\\', '\\midrule']
for st, lab in (('main', 'main'), ('lo', 'low')):
    for arm, nm in (('pw16', '\\pw-16'), ('pw32', '\\pw-32'), ('pw64', '\\pw-64'), ('pw128', '\\pw-128'), ('pw_cv', '\\pw-cv')):
        cap, ext = q12r[st]['gain']['cap'][arm], q12r[st]['gain']['ext'][arm]
        share = q12r[st]['info']['ext']['share_at_cap'].get(arm)
        ex.append('%s & %s & %s & %s & %s \\\\' % (lab if arm == 'pw16' else '', nm, star(cap, 'g'), star(ext, 'g'), '--' if share is None else '%.0f\\%%' % (100 * share)))
ex += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(OUT + '/tab_ext.tex', 'w', encoding='utf-8').write('\n'.join(ex) + '\n')
print('tab_ext.tex written;', len(ex), 'lines')


# =========================================================== q16: fair baselines on THINGS and Perturb-seq (tab_base.tex: primary readout; tab_base_app.tex: both readouts, all arms)
if os.path.exists(POS + '/q16/q16_result.json'):
    q16 = L('q16/q16_result.json')
    NAMES = [('ridge', 'ridge on the features'), ('mse', '\\mse{}'), ('mse_recal', '\\mse{}, recalibrated'), ('corr', 'correlation'), ('corrmse', 'correlation $+\\,0.03$ \\mse{}'), ('msecorr', '\\mse{} $+$ correlation'),
             ('best', 'best baseline per cell'), ('pw_cv', '\\pw-cv'), ('snr_cv', '\\snr-cv')]

    def cellq(ds, rd, arm):
        g = q16[ds]['readouts'][rd]['groups']['pooled']
        s = '%.4f' % g['score'][arm]
        if arm == 'pw_cv':
            return '%s & ' % s
        d = g['pw_cv_vs'][arm] if arm in g['pw_cv_vs'] else None
        return '%s & %s %s' % (s, sg(d['d']), ci(d['ci'])) if d else '%s & ' % s
    tb = ['\\begin{table*}[t]', '\\caption{\\textbf{Tuned baselines on THINGS and Perturb-seq.} Mean held-out correlation (40 cells) when every arm gets the same learning-rate grid (four rates per input), an epoch grid up to 400, and a readout ridge chosen per output on the inner fold; '
          '$\\Delta$ is \\pw-cv minus the row, with the 95\\% paired cluster-bootstrap interval. The ``best baseline\'\' picks, in every cell, the arm with the highest inner-validation score among the six rows above it.}',
          '\\label{tab:base}', '\\centering\\small', '\\begin{tabular}{lcccc}', '\\toprule', ' & \\multicolumn{2}{c}{THINGS} & \\multicolumn{2}{c}{Perturb-seq} \\\\', 'Arm & score & $\\Delta$ & score & $\\Delta$ \\\\', '\\midrule']
    for arm, nm in NAMES:
        if arm == 'pw_cv':
            tb.append('\\midrule')
        tb.append('%s & %s & %s \\\\' % (nm, cellq('things', 'per', arm), cellq('perturb', 'per', arm)))
    tb += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    open(OUT + '/tab_base.tex', 'w', encoding='utf-8').write('\n'.join(tb) + '\n')
    ta = []
    for ds, title in (('things', 'THINGS'), ('perturb', 'Perturb-seq')):
        arms = q16[ds]['arms'] + ['mse_recal', 'pw_cv', 'snr_cv', 'best']
        ta += ['\\begin{table}[h]', '\\caption{\\textbf{%s, tuned baselines, all arms.} Pooled score and difference from \\mse{} (95\\%% interval) with one readout ridge per output (primary) and one shared ridge.}' % title,
               '\\label{tab:base_%s}' % ds, '\\centering\\footnotesize\\setlength{\\tabcolsep}{2.5pt}', '\\begin{tabular}{lcccc}', '\\toprule', ' & \\multicolumn{2}{c}{per output} & \\multicolumn{2}{c}{shared} \\\\', 'Arm & score & minus \\mse{} & score & minus \\mse{} \\\\', '\\midrule']
        for arm in arms:
            cells = []
            for rd in ('per', 'shared'):
                g = q16[ds]['readouts'][rd]['groups']['pooled']
                d = g['vs_mse'].get(arm)
                cells.append('%.4f & %s' % (g['score'][arm], '%s %s' % (sg(d['d']), ci(d['ci'])) if d else ''))
            nm = {'mse_recal': '\\mse{}, recalibrated', 'pw_cv': '\\pw-cv', 'snr_cv': '\\snr-cv', 'best': 'best baseline', 'ridge': 'ridge', 'mse': '\\mse{}', 'corr': 'correlation', 'corrmse': 'corr.~$+0.03$\\,\\mse{}', 'msecorr': '\\mse{}$+$corr.'}.get(
                arm, arm.replace('pw', '\\pw-').replace('snr', '\\snr-') if arm.startswith(('pw', 'snr')) else arm)
            if ds == 'perturb' and arm == 'snr_cv':
                continue        # on Perturb-seq the only signal-to-noise arm is SNR-32, so SNR-cv equals it
            ta.append('%s & %s \\\\' % (nm, ' & '.join(cells)))
        ta += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    open(OUT + '/tab_base_app.tex', 'w', encoding='utf-8').write('\n'.join(ta) + '\n')
    print('tab_base.tex and tab_base_app.tex written')


# =========================================================== unified comparison against tuned baselines (tab_unified.tex): Algonauts per fold (q17), THINGS and Perturb-seq (q16, pre-specified)
q17 = L('q17/q17_summary.json')
q16 = L('q16/q16_result.json')
u = ['\\begin{table*}[t]', '\\caption{\\textbf{Equal-weight whitened losses against tuned baselines.} \\emph{Top:} Algonauts 2025, three-seed ensembles on four folds (2 and 8 never used for a choice); learning rates of \\mse{} and of the correlation losses selected on folds 5 and 7 ($3\\times10^{-4}$), \\snr-128 and \\pw-128 ($K$-wide head) at the default $10^{-3}$; the 9-epoch \\mse{} at the default rate is the strongest baseline run; ridge uses the same features; corr.$+$: correlation loss plus $0.03$\\,\\mse; \\mse$+$c.: their sum. \\emph{Bottom:} THINGS and Perturb-seq, 40 cells, all arms tuned on the same grids (readout ridge per output or shared); \\pw-cv chooses $K$ and rate on the inner fold. $\\Delta$ with 95\\% cluster-bootstrap intervals.}',
     '\\label{tab:unified}', '\\centering\\footnotesize\\setlength{\\tabcolsep}{3.5pt}', '\\begin{tabular}{lccccccccc}', '\\toprule',
     'Fold & ridge & banded & \\mse{} & \\mse{}, 9 ep. & corr.$+$ & \\mse$+$c. & \\pw-128 & \\snr-128 & \\snr-128 $-$ strongest \\\\', '\\midrule']
for f in ('5', '7', '2', '8'):
    sc = q17['score']
    m = q17['main'][f]
    m9 = L('q4a/snr12_vs_mse9_f%s.json' % f)
    q19 = L('ridge/q19_summary.json')['scores']
    u.append('%s & %.4f & %.4f & %.4f & %.4f & %.4f & %.4f & %.4f & %.4f & %s %s \\\\' % (f, q19['ridge'][f], q19['banded'][f], sc['mselr3e4'][f], m9['control']['score'], sc['corrmse'][f], sc['msecorr'][f], sc['pw'][f], sc['snr'][f], sg(m9['difference']['diff']), ci(m9['difference']['ci95'])))
u += ['\\end{tabular}', '\\par\\smallskip', '\\begin{tabular}{llcccc}', '\\toprule', 'Data & Readout & \\pw-cv score & $\\Delta$ to \\mse{} & $\\Delta$ to ridge on features & $\\Delta$ to recalibrated \\mse{} \\\\', '\\midrule']
for ds, nm in (('things', 'THINGS'), ('perturb', 'Perturb-seq')):
    for rd, rn in (('per', 'per output'), ('shared', 'shared')):
        g = q16[ds]['readouts'][rd]['groups']['pooled']
        cells = ['%s %s' % (sg(g['pw_cv_vs'][a]['d']), ci(g['pw_cv_vs'][a]['ci'])) for a in ('mse', 'ridge', 'mse_recal')]
        u.append('%s & %s & %.4f & %s \\\\' % (nm if rd == 'per' else '', rn, g['score']['pw_cv'], ' & '.join(cells)))
u += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(OUT + '/tab_unified.tex', 'w', encoding='utf-8').write('\n'.join(u) + '\n')
print('tab_unified.tex written')

# =========================================================== q19: linear and banded ridge on Algonauts (tab_ridge.tex)
rs = L('ridge/q19_summary.json')
cfg = rs['selected']
tb = L('ridge/server/selected.json')['table']
t = ['\\begin{table}[!h]', '\\caption{\\textbf{Linear ridge regression on Algonauts: configurations compared on folds 5 and 7} (mean correlation on the held-out fold). PCA: principal components kept per feature stream (-- none). Delays in time points of 1.49\\,s; negative delays use later stimulus. The selected configuration is in bold.}',
     '\\label{tab:ridge_grid}', '\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{rllcc}', '\\toprule', 'Columns & PCA & Delays & fold 5 & fold 7 \\\\', '\\midrule']
for name in sorted(tb, key=lambda n: -tb[n]):
    j5, j7 = L('ridge/server/%s_f5.json' % name), L('ridge/server/%s_f7.json' % name)
    d = j5['delays']
    step = d[1] - d[0] if len(d) > 1 else 0
    ds = ('%d' % d[0]) if len(d) == 1 else ('$%d$ to $%d$%s' % (d[0], d[-1], '' if step == 1 else ', step %d' % step))
    cells = ['%d' % j5['dim'], '--' if j5['pca'] is None else str(j5['pca']), ds, '%.4f' % j5['score'], '%.4f' % j7['score']]
    if name == cfg:
        cells = ['\\textbf{%s}' % c for c in cells]
    t.append(' & '.join(cells) + ' \\\\')
t += ['\\bottomrule', '\\end{tabular}', '\\end{table}', '']
t += ['\\begin{table}[!h]', '\\caption{\\textbf{Linear baselines against the networks on Algonauts}: difference in mean correlation, candidate minus control, with the 95\\% paired cluster-bootstrap interval. Folds 2 and 8 were not used to select the configuration.}', '\\label{tab:ridge_cmp}', '\\centering\\scriptsize\\setlength{\\tabcolsep}{4pt}',
      '\\begin{tabular}{lcccc}', '\\toprule', 'Comparison & fold 5 & fold 7 & fold 2 & fold 8 \\\\', '\\midrule']
for key, label in (('snr_vs_ridge', '\\snr-128 $-$ ridge'), ('snr_vs_banded', '\\snr-128 $-$ banded ridge'), ('pw_vs_ridge', '\\pw-128 $-$ ridge'), ('pw_vs_banded', '\\pw-128 $-$ banded ridge'),
                   ('ridge_vs_mse3e4', 'ridge $-$ \\mse{}'), ('banded_vs_mse3e4', 'banded ridge $-$ \\mse{}'), ('ridge_vs_mse9', 'ridge $-$ \\mse{}, 9 ep.'), ('banded_vs_mse9', 'banded ridge $-$ \\mse{}, 9 ep.')):
    r = rs['comparisons'][key]
    t.append('%s & %s \\\\' % (label, ' & '.join('%s %s' % (sg(r[f]['diff']), ci(r[f]['ci'])) for f in ('5', '7', '2', '8'))))
t += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
open(OUT + '/tab_ridge.tex', 'w', encoding='utf-8').write('\n'.join(t) + '\n')
print('tab_ridge.tex written')

# =========================================================== appendix: Algonauts, all losses at all rates (tab_alg_lr.tex replaced by the q17 grid)
rows_ = [('\\mse{}, $1\\times10^{-4}$', 'mselr1e4'), ('\\mse{}, $1.5\\times10^{-4}$', 'mselr15e5'), ('\\mse{}, $3\\times10^{-4}$', 'mselr3e4'), ('\\mse{}, $6\\times10^{-4}$', 'mselr6e4'), ('\\mse{}, $10^{-3}$', 'mselr1e3'),
         ('correlation, $3\\times10^{-4}$', 'corr'), ('corr. $+0.03$\\,\\mse{}, $3\\times10^{-4}$', 'corrmse'), ('\\mse{} $+$ corr., $3\\times10^{-4}$', 'msecorr'),
         ('\\snr-128, $1.5\\times10^{-4}$', 'snrlr15e5'), ('\\snr-128, $3\\times10^{-4}$', 'snrlr3e4'), ('\\snr-128, $6\\times10^{-4}$', 'snrlr6e4'), ('\\snr-128, $10^{-3}$', 'snr'),
         ('\\pw-128 ($K$-wide head), $10^{-3}$', 'pw'), ('\\pw-128 (full-width head), $10^{-3}$', 'pwf')]
g_ = ['\\begin{table*}[t]', '\\caption{\\textbf{Algonauts 2025: all losses over the learning rate} (peak rate of the one-cycle schedule, 12 epochs): three-seed ensemble score per fold. The correlation losses were run at $\\{3\\times10^{-4},10^{-3},3\\times10^{-3}\\}$ on folds 5 and 7 and at the selected rate on folds 2 and 8; because all three selected the lowest rate, $10^{-4}$ was added on folds 5 and 7, where it was worse for all three (' + ', '.join('%.4f' % (sum(L('q17/battery/q17_%slr1e4_vs_mse_f%d/battery.json' % (a_, f_))['candidate']['score'] for f_ in (5, 7)) / 2) for a_ in ('corr', 'corrmse', 'msecorr')) + ' against ' + ', '.join('%.4f' % q17['dev_score'][a] for a in ('corr', 'corrmse', 'msecorr')) + ').}',
      '\\label{tab:alg_lr}', '\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}', '\\begin{tabular}{lcccc}', '\\toprule', 'Loss and rate & fold 5 & fold 7 & fold 2 & fold 8 \\\\', '\\midrule']
for lab, k in rows_:
    g_.append('%s & %s \\\\' % (lab, ' & '.join('%.4f' % q17['score'][k][f] for f in ('5', '7', '2', '8'))))
g_ += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
open(OUT + '/tab_alg_lr.tex', 'w', encoding='utf-8').write('\n'.join(g_) + '\n')
print('tab_alg_lr.tex rewritten from q17')
