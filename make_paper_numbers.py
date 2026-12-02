# -*- coding: utf-8 -*-
"""make_paper_numbers.py (2026-11-30): writes main/gen/numbers.tex (LaTeX macros for every number quoted in the text) and gen/numbers_provenance.json from the primary result files.
Nothing in the paper text is typed by hand where a macro exists; every macro records the file and key it was read from.  Macros whose source does not exist yet are not written: the text
then falls back to the \providecommand default defined at the top of numbers.tex (a visible [TBD])."""
import json
import os
import re

POS = os.environ.get('RESULTS_DIR', 'results')                 # folder with the result files
OUT = os.environ.get('GEN_DIR', 'gen')                         # where the macros and tables are written
os.makedirs(OUT, exist_ok=True)
M, PROV = {}, {}


def put(name, text, source):
    M[name] = text
    PROV[name] = source


def sg(x, nd=4):
    t = ('%+.' + str(nd) + 'f') % x
    return t.replace('-', '\\ensuremath{-}')          # typographic minus in running text


def load(p):
    return json.load(open(POS + '/' + p))


# ---------------------------------------------------------------- Algonauts: variance concentration (perdir_all_b12.json = the 12-epoch triple)
d = load('perdir/perdir_all_b12.json')['mean_over_folds']['variance']
tv = [d['top128'][f]['train_var_share'] for f in d['top128']]
ty = [d['top128'][f]['yx_var_share'] for f in d['top128']]
put('algTopVar', '%.0f' % (100 * sum(tv) / len(tv)), 'perdir/perdir_all_b12.json mean_over_folds.variance.top128.train_var_share (mean of 4 folds)')
put('algTopYx', '%.1f' % (100 * sum(ty) / len(ty)), 'perdir/perdir_all_b12.json mean_over_folds.variance.top128.yx_var_share (mean of 4 folds)')

# ---------------------------------------------------------------- Algonauts: SNR-128 minus MSE (12 epochs each), q4a
diffs, rels, cis = {}, {}, {}
for f in (5, 7, 2, 8):
    j = load('q4a/snr12_vs_mse12_f%d.json' % f)
    diffs[f] = j['difference']['diff']
    cis[f] = j['difference']['ci95']
    rels[f] = 100 * j['difference']['diff'] / j['control']['score']
    put('algSnrMse%s' % {5: 'Five', 7: 'Seven', 2: 'Two', 8: 'Eight'}[f], sg(diffs[f]), 'q4a/snr12_vs_mse12_f%d.json difference.diff' % f)
    put('algSnrMseCi%s' % {5: 'Five', 7: 'Seven', 2: 'Two', 8: 'Eight'}[f], '[%s, %s]' % (sg(cis[f][0]), sg(cis[f][1])), 'q4a/snr12_vs_mse12_f%d.json difference.ci95' % f)
put('algSnrMseMin', sg(min(diffs.values())), 'min over the four folds of q4a snr12_vs_mse12')
put('algSnrMseMax', sg(max(diffs.values())), 'max over the four folds of q4a snr12_vs_mse12')
put('algSnrMseRelMin', '%.1f' % min(rels.values()), 'difference / score of the MSE control, min over folds')
put('algSnrMseRelMax', '%.1f' % max(rels.values()), 'difference / score of the MSE control, max over folds')

# ---------------------------------------------------------------- omitted: the differences on the hidden test sets quoted in the text come from the challenge's scoring of submitted predictions

# ---------------------------------------------------------------- THINGS (q7 main run)
th = load('things/q7/q7_result_all.json')
put('thingsMse', '%.4f' % th['pooled']['mse']['r_primary'], 'things/q7/q7_result_all.json pooled.mse.r_primary')
for arm, nm in (('pw128', 'PwHundred'), ('snr128', 'SnrHundred'), ('pw32', 'PwThirtyTwo'), ('pw_cv', 'PwCv')):
    c = th['contrasts']['%s - mse' % arm]
    put('things%sGain' % nm, sg(c['diff']), 'things/q7/q7_result_all.json contrasts[%s - mse].diff' % arm)
    put('things%sRel' % nm, '%.1f' % c['rel_pct'], 'things/q7/q7_result_all.json contrasts[%s - mse].rel_pct' % arm)
put('thingsPwRel', M['thingsPwHundredRel'], 'alias of thingsPwHundredRel')
put('thingsSnrRel', M['thingsSnrHundredRel'], 'alias of thingsSnrHundredRel')

# ---------------------------------------------------------------- Perturb-seq (q8 main run)
pe = load('perturb/q8/q8_result_all.json')
put('pertMse', '%.4f' % pe['pooled']['mse']['r_primary'], 'perturb/q8/q8_result_all.json pooled.mse.r_primary')
for arm, nm in (('pw128', 'PwHundred'), ('pw_cv', 'PwCvGain'), ('snr_cv', 'SnrCvGain')):
    c = pe['contrasts']['%s - mse' % arm]
    put('pert' + nm if nm.endswith('Gain') else 'pert' + nm + 'Gain', sg(c['diff']), 'perturb/q8/q8_result_all.json contrasts[%s - mse].diff' % arm)
put('pertPwHundred', M['pertPwHundredGain'], 'alias')

# ---------------------------------------------------------------- learning-rate controls: THINGS alternative rates (q7_alt), Perturb-seq alternative and lower rates (q8_alt, q8_alt_lo)
tha = load('things/q7/q7_alt_result_all.json')
put('thingsAltMse', '%.4f' % tha['pooled']['mse']['r_primary'], 'things/q7/q7_alt_result_all.json pooled.mse.r_primary')
put('thingsMseDrop', '%.4f' % (th['pooled']['mse']['r_primary'] - tha['pooled']['mse']['r_primary']), 'pooled MSE score at the main rates minus at the other rates (CLIP 1e-4 -> 1e-3, DINOv2 1e-5 -> 3e-5)')
for arm, nm in (('pw128', 'PwHundred'), ('snr128', 'SnrHundred'), ('pw32', 'PwThirtyTwo')):
    c = tha['contrasts']['%s - mse' % arm]
    put('thingsAlt%sGain' % nm, sg(c['diff']), 'things/q7/q7_alt_result_all.json contrasts[%s - mse].diff' % arm)
    put('thingsAlt%sRel' % nm, '%.1f' % c['rel_pct'], 'things/q7/q7_alt_result_all.json contrasts[%s - mse].rel_pct' % arm)
put('thingsPwHundredMainScore', '%.4f' % th['pooled']['pw128']['r_primary'], 'things/q7/q7_result_all.json pooled.pw128.r_primary')
put('thingsPwHundredAltScore', '%.4f' % tha['pooled']['pw128']['r_primary'], 'things/q7/q7_alt_result_all.json pooled.pw128.r_primary')
for tag, p in (('Alt', 'perturb/q8/q8_alt_result_all.json'), ('Lo', 'perturb/q8/q8_alt_lo_result_all.json')):
    q = load(p)
    put('pert%sMse' % tag, '%.4f' % q['pooled']['mse']['r_primary'], p + ' pooled.mse.r_primary')
    put('pert%sPwCvScore' % tag, '%.4f' % q['pooled']['pw_cv']['r_primary'], p + ' pooled.pw_cv.r_primary')
    for arm, nm in (('pw_cv', 'PwCvGain'), ('snr_cv', 'SnrCvGain'), ('pw128', 'PwHundred')):
        c = q['contrasts']['%s - mse' % arm]
        put('pert%s%s' % (tag, nm), sg(c['diff']), p + ' contrasts[%s - mse].diff' % arm)
put('pertPwCvScore', '%.4f' % pe['pooled']['pw_cv']['r_primary'], 'perturb/q8/q8_result_all.json pooled.pw_cv.r_primary')
mses = [pe['pooled']['mse']['r_primary'], load('perturb/q8/q8_alt_result_all.json')['pooled']['mse']['r_primary'], load('perturb/q8/q8_alt_lo_result_all.json')['pooled']['mse']['r_primary']]
pcvs = [pe['pooled']['pw_cv']['r_primary'], load('perturb/q8/q8_alt_result_all.json')['pooled']['pw_cv']['r_primary'], load('perturb/q8/q8_alt_lo_result_all.json')['pooled']['pw_cv']['r_primary']]
put('pertMseLrRange', '%.4f' % (max(mses) - min(mses)), 'range of the pooled MSE score over the three learning-rate settings of q8, q8_alt, q8_alt_lo')
put('pertPwCvLrRange', '%.4f' % (max(pcvs) - min(pcvs)), 'range of the pooled PW-cv score over the three learning-rate settings')
for k, n in (('pw16', 'PwSixteen'), ('pw32', 'PwThirtyTwo'), ('pw64', 'PwSixtyFour')):
    put('pert%sGain' % n, sg(pe['contrasts']['%s - mse' % k]['diff']), 'perturb/q8/q8_result_all.json contrasts[%s - mse].diff' % k)

# ---------------------------------------------------------------- omitted: the differences on the hidden test sets quoted in the text come from the challenge's scoring of submitted predictions

# ---------------------------------------------------------------- q10 (training-set size), q13 (whitened-output head), q14 (rank shuffle)
q10 = load('perturb/q10/q10_result.json')
for ds, tag in (('things', 'things'), ('perturb', 'pert')):
    r = q10[ds]
    for f, nm in (('f25', 'Quarter'), ('f50', 'Half'), ('f100', 'Full')):
        put('%sKstar%s' % (tag, nm), str(r['kstar'][f]['point']), 'perturb/q10/q10_result.json %s.kstar[%s].point' % (ds, f))
        put('%sKstarFit%s' % (tag, nm), '%.0f' % r['kstar_parabola'][f]['point'], 'perturb/q10/q10_result.json %s.kstar_parabola[%s].point' % (ds, f))
for f, nm in (('f25', 'Quarter'), ('f50', 'Half'), ('f100', 'Full')):
    g = q10['things']['gain'][f]['32']['g']
    put('thingsPwThirtyTwoRel%s' % nm, '%.1f' % (100 * g / q10['things']['score'][f]['mse']), 'perturb/q10 things gain[%s][32] / score[%s][mse]' % (f, f))
    put('pertPwHundredGain%s' % nm, sg(q10['perturb']['gain'][f]['128']['g']), 'perturb/q10 perturb gain[%s][128]' % f)

q13 = load('perturb/q13/q13_result.json')
wt = [q13['things']['settings']['main']['wo_minus_pw'][str(K)]['d'] for K in (8, 16, 32)]
put('thingsWoMinusPwMin', sg(max(wt)), 'perturb/q13 things main wo_minus_pw K=8,16,32 (smallest magnitude)')
put('thingsWoMinusPwMax', sg(min(wt)), 'perturb/q13 things main wo_minus_pw K=8,16,32 (largest magnitude)')
put('thingsWoMinusPwHundred', sg(q13['things']['settings']['main']['wo_minus_pw']['128']['d']), 'perturb/q13 things main wo_minus_pw K=128')
wp = [q13['perturb']['settings']['main']['wo_minus_pw'][str(K)]['d'] for K in (8, 16, 32, 64)]
put('pertWoMinusPwMin', sg(max(wp)), 'perturb/q13 perturb main wo_minus_pw K=8..64 (smallest magnitude)')
put('pertWoMinusPwMax', sg(min(wp)), 'perturb/q13 perturb main wo_minus_pw K=8..64 (largest magnitude)')
wm = [q13['perturb']['settings']['main']['gain_wo'][str(K)]['g'] for K in (8, 16, 32, 64)]
put('pertWoMinusMseMin', sg(max(wm)), 'perturb/q13 perturb main gain_wo K=8..64 (smallest magnitude)')
put('pertWoMinusMseMax', sg(min(wm)), 'perturb/q13 perturb main gain_wo K=8..64 (largest magnitude)')

q14 = load('perturb/q14/q14_result.json')
for ds, tag in (('perturb', 'pert'), ('things', 'things')):
    r = q14[ds]
    put('%sMseShuf' % tag, '%.4f' % r['mse_score']['shuf'], 'perturb/q14 %s mse_score.shuf' % ds)
    put('%sPwHundredShufPct' % tag, ('%.1f' % r['gain_pct']['shuf']['128']['g']).replace('-', '\\ensuremath{-}'), 'perturb/q14 %s gain_pct.shuf[128]' % ds)
    put('%sPwHundredOrigPct' % tag, ('%.1f' % r['gain_pct']['orig']['128']['g']).replace('-', '\\ensuremath{-}'), 'perturb/q14 %s gain_pct.orig[128]' % ds)
    put('%sPwHundredShufScore' % tag, '%.4f' % (r['mse_score']['shuf'] + r['gain']['shuf']['128']['g']), 'perturb/q14 %s mse_score.shuf + gain.shuf[128]' % ds)
    put('%sPwHundredOrigScore' % tag, '%.4f' % (r['mse_score']['orig'] + r['gain']['orig']['128']['g']), 'perturb/q14 %s mse_score.orig + gain.orig[128]' % ds)
    d = r['delta']['128']
    put('%sDeltaHundred' % tag, sg(d['d']), 'perturb/q14 %s delta[128].d' % ds)
    put('%sDeltaHundredCi' % tag, '[%s, %s]' % (sg(d['ci'][0]), sg(d['ci'][1])), 'perturb/q14 %s delta[128].ci' % ds)

# ---------------------------------------------------------------- Algonauts: ranges quoted in the text (q4a, q4b, q5, q6 comparison files)
def rng(paths, name_lo, name_hi, what):
    v = [load(p)['difference']['diff'] for p in paths]
    put(name_lo, sg(min(v)), what + ' (min)')
    put(name_hi, sg(max(v)), what + ' (max)')


FOLDS_ = (5, 7, 2, 8)
rng(['q4a/snr12_vs_mse%d_f%d.json' % (e, f) for e in (12, 9, 6) for f in FOLDS_], 'algEpochMin', 'algEpochMax', 'q4a SNR-128 (12 ep) minus plain MSE trained 12, 9 or 6 epochs, four folds')
put('algEsevenGain', sg(load('q5/q5_E7_snr_vs_mse_f5.json')['difference']['diff']), 'q5/q5_E7_snr_vs_mse_f5.json difference.diff (21-model ensemble, fold 5)')
rng(['q5/q5_pwk%d_vs_mse_f%d.json' % (k, f) for k in (256, 512) for f in FOLDS_], 'algPwBigMin', 'algPwBigMax', 'q5 PW-256 and PW-512 minus MSE, four folds')
rng(['q5/q5_pwk32_vs_mse_f%d.json' % f for f in FOLDS_], 'algPwThirtyTwoMin', 'algPwThirtyTwoMax', 'q5 PW-32 minus MSE, four folds')
rng(['q4b/snr15_vs_pw15_f%d.json' % f for f in FOLDS_] + ['q4b/snr18_vs_pw18_f%d.json' % f for f in FOLDS_], 'algSnrPwLongMin', 'algSnrPwLongMax', 'q4b SNR-128 minus PW-128 at 15 and 18 epochs, four folds')
rng(['q6/snr15_vs_pw512e15_f8.json', 'q6/snr18_vs_pw512e18_f8.json'], 'algSnrPwFiveTwelveFoldEightMin', 'algSnrPwFiveTwelveFoldEightMax', 'q6 SNR-128 minus PW-512 at 15 and 18 epochs, fold 8')

# ---------------------------------------------------------------- Algonauts loss-metric controls recomputed on the development folds (ctl_extra.py): unwhitened top-128 principal directions and full noise whitening, minus plain MSE
for fam, nm in (('pca128_vs_mse', 'algPcaRaw'), ('gls_vs_mse', 'algGls')):
    for f, fn in ((5, 'Five'), (7, 'Seven')):
        b = load('ctl/ctl_%s_f%d.json' % (fam, f))['difference']
        put('%s%s' % (nm, fn), sg(b['diff']), 'ctl/ctl_%s_f%d.json difference.diff' % (fam, f))
        put('%sCi%s' % (nm, fn), '[%s, %s]' % (sg(b['ci95'][0]), sg(b['ci95'][1])), 'ctl/ctl_%s_f%d.json difference.ci95' % (fam, f))

# ---------------------------------------------------------------- q10 merged analysis: ratios of the fitted best K and the post-peak slopes
for ds, tag in (('things', 'things'), ('perturb', 'pert')):
    r = q10[ds]
    rh, rq = r['Q1p_ratio_f50_over_f100'], r['Q1p_ratio_f25_over_f100']
    f2 = lambda d: '%.2f' % (d['point'] if isinstance(d, dict) and 'point' in d else d)
    ci2 = lambda d: '[%.2f, %.2f]' % tuple(d['ci90']) if isinstance(d, dict) and 'ci90' in d else ''
    put('%sKratioHalf' % tag, f2(rh), 'perturb/q10/q10_result.json %s.Q1p_ratio_f50_over_f100' % ds)
    put('%sKratioHalfCi' % tag, ci2(rh), 'perturb/q10/q10_result.json %s.Q1p_ratio_f50_over_f100.ci' % ds)
    put('%sKratioQuarter' % tag, f2(rq), 'perturb/q10/q10_result.json %s.Q1p_ratio_f25_over_f100' % ds)
    put('%sKratioQuarterCi' % tag, ci2(rq), 'perturb/q10/q10_result.json %s.Q1p_ratio_f25_over_f100.ci' % ds)
    for f, nm in (('f25', 'Quarter'), ('f50', 'Half'), ('f100', 'Full')):
        sl = r['decline_slope'][f]
        put('%sSlope%s' % (tag, nm), sg(sl['point'] if isinstance(sl, dict) and 'point' in sl else sl), 'perturb/q10/q10_result.json %s.decline_slope[%s]' % (ds, f))

# ---------------------------------------------------------------- q11: Algonauts, plain MSE retuned over the learning rate (read only when the summary exists)
if os.path.exists(POS + '/q11/q11_summary.json'):
    q11 = load('q11/q11_summary.json')
    put('qelTunedLr', q11['tuned_lr'].replace('e-', '\\times10^{-') + '}' if 'e-' in q11['tuned_lr'] else q11['tuned_lr'], 'q11/q11_summary.json tuned_lr')
    names = {'5': 'Five', '7': 'Seven', '2': 'Two', '8': 'Eight'}
    for f, nm in names.items():
        m = q11['main'][f]
        put('qelMain%s' % nm, sg(m['diff']), 'q11/q11_summary.json main[%s].diff (SNR-128 minus plain MSE at the tuned learning rate)' % f)
        put('qelMainCi%s' % nm, '[%s, %s]' % (sg(m['ci'][0]), sg(m['ci'][1])), 'q11/q11_summary.json main[%s].ci' % f)
        put('qelMainRel%s' % nm, '%.1f' % (100 * m['diff'] / m['mse_tuned']), 'main[%s].diff / main[%s].mse_tuned' % (f, f))
    dv = [q11['main'][f]['diff'] for f in names]
    put('qelMainMin', sg(min(dv)), 'q11 min over folds of SNR-128 minus tuned MSE')
    put('qelMainMax', sg(max(dv)), 'q11 max over folds of SNR-128 minus tuned MSE')
    rl = [100 * q11['main'][f]['diff'] / q11['main'][f]['mse_tuned'] for f in names]
    put('qelMainRelMin', '%.1f' % min(rl), 'q11 min over folds, percent of the tuned-MSE score')
    put('qelMainRelMax', '%.1f' % max(rl), 'q11 max over folds, percent of the tuned-MSE score')
    put('qelRangeMse', '%.4f' % (sum(q11['ranges'][f]['mse'] for f in names) / 4), 'q11 mean over folds of the range of the plain-MSE ensemble score over lr 1.5e-4, 6e-4, 1e-3 (default)')
    put('qelRangeSnr', '%.4f' % (sum(q11['ranges'][f]['snr'] for f in names) / 4), 'q11 mean over folds of the range of the SNR-128 ensemble score over the same learning rates')
    put('qelReading', q11['predictions']['reading'].replace('_', ' '), 'q11/q11_summary.json predictions.reading')

# ---------------------------------------------------------------- exploratory safeguard: plain MSE as one more candidate of the validation selection (point estimates; perturb/spectra/safety_sel.json)
ss = load('perturb/spectra/safety_sel.json')
put('thingsMseOrPwGain', sg(ss['things']['diff_vs_mse']['mse_or_pw5']), 'perturb/spectra/safety_sel.json things.diff_vs_mse.mse_or_pw5 (exploratory, point estimate)')
put('pertMseOrPwGain', sg(ss['perturb']['diff_vs_mse']['mse_or_pw5']), 'perturb/spectra/safety_sel.json perturb.diff_vs_mse.mse_or_pw5 (exploratory, point estimate)')
put('pertMseChosenCells', str(ss['perturb']['choice_mse_or_pw5']['mse']), 'perturb/spectra/safety_sel.json perturb.choice_mse_or_pw5.mse (cells of 40 in which plain MSE was chosen)')
put('thingsMseChosenCells', str(ss['things']['choice_mse_or_pw5']['mse']), 'perturb/spectra/safety_sel.json things.choice_mse_or_pw5.mse')

# ---------------------------------------------------------------- q12: Perturb-seq, epoch grid extended from 100 to 400
q12 = load('perturb/q12/q12_result.json')
for st, tag in (('main', 'Main'), ('lo', 'Lo')):
    g = q12[st]['gain']['ext']['pw_cv']
    put('qtwelve%sPwCv' % tag, sg(g['g']), 'perturb/q12/q12_result.json %s.gain.ext.pw_cv.g' % st)
    put('qtwelve%sPwCvCi' % tag, '[%s, %s]' % (sg(g['ci'][0]), sg(g['ci'][1])), 'perturb/q12/q12_result.json %s.gain.ext.pw_cv.ci' % st)
    put('qtwelve%sPwCvScore' % tag, '%.4f' % q12[st]['info']['ext']['score']['pw_cv'], 'perturb/q12 %s info.ext.score.pw_cv' % st)
    put('qtwelve%sMseScore' % tag, '%.4f' % q12[st]['info']['ext']['score']['mse'], 'perturb/q12 %s info.ext.score.mse' % st)
    put('qtwelve%sPwHundred' % tag, sg(q12[st]['gain']['ext']['pw128']['g']), 'perturb/q12 %s gain.ext.pw128' % st)
put('qtwelveLoCapCvShare', '%.0f' % (100 * q12['lo']['info']['ext']['share_at_cap']['pw64']), 'perturb/q12 lo info.ext.share_at_cap.pw64 (percent of runs at the 400-epoch cap)')
put('pertBestMseScore', '%.4f' % max(float(M['pertMse']), float(M['pertAltMse']), float(M['pertLoMse']), float(M['qtwelveMainMseScore']), float(M['qtwelveLoMseScore'])), 'largest pooled MSE score over the learning-rate settings (cap 100 and extended)')
put('pertBestPwCvScore', '%.4f' % max(float(M['pertPwCvScore']), float(M['pertAltPwCvScore']), float(M['pertLoPwCvScore']), float(M['qtwelveMainPwCvScore']), float(M['qtwelveLoPwCvScore'])), 'largest pooled PW-cv score over the learning-rate settings (cap 100 and extended)')

# ---------------------------------------------------------------- q15: block-wise rank shuffle (read only when the result exists)
if os.path.exists(POS + '/perturb/q15/q15_result.json'):
    q15 = load('perturb/q15/q15_result.json')
    for b, nm in ((1, 'One'), (4, 'Four'), (16, 'Sixteen'), (64, 'SixtyFour'), (128, 'Full')):
        put('qfifteenG%s' % nm, sg(q15['perturb']['gain'][str(b)]['128']['g']), 'perturb/q15/q15_result.json perturb.gain[%d][128].g' % b)
        put('qfifteenGCi%s' % nm, '[%s, %s]' % (sg(q15['perturb']['gain'][str(b)]['128']['ci'][0]), sg(q15['perturb']['gain'][str(b)]['128']['ci'][1])), 'perturb/q15 perturb.gain[%d][128].ci' % b)
        put('qfifteenMse%s' % nm, '%.4f' % q15['perturb']['mse_score'][str(b)], 'perturb/q15 perturb.mse_score[%d]' % b)
    for b, nm in ((1, 'One'), (4, 'Four'), (128, 'Full')):
        put('qfifteenThingsGThirtyTwo%s' % nm, sg(q15['things']['gain'][str(b)]['32']['g']), 'perturb/q15 things.gain[%d][32].g' % b)
    d4 = q15['things']['delta']['4']['32']
    put('qfifteenThingsDeltaFourThirtyTwo', sg(d4['d']), 'perturb/q15 things.delta[4][32].d')
    put('qfifteenThingsDeltaFourThirtyTwoCi', '[%s, %s]' % (sg(d4['ci'][0]), sg(d4['ci'][1])), 'perturb/q15 things.delta[4][32].ci')
    put('qfifteenThingsThirtyTwoMaxAbs', '%.4f' % max(abs(q15['things']['delta'][str(b)]['32']['d']) for b in (4, 16, 64, 128)), 'perturb/q15 max over B of |things.delta[B][32].d|')

# ---------------------------------------------------------------- Algonauts: direct PW-128 comparison, recalibration check and resampling by episodes (q17, CPU comparisons)
Q17B = 'q17/battery/q17_%s_f%d/battery.json'
rng([Q17B % ('pw_vs_mse', f) for f in FOLDS_], 'algPwHundredMin', 'algPwHundredMax', 'q17 PW-128 minus MSE, four folds')
rng([Q17B % ('recalmse_vs_mse', f) for f in FOLDS_], 'algRecalMseMin', 'algRecalMseMax', 'q17 recalibrated MSE minus MSE, four folds (folds 5 and 7 in-sample)')
rng([Q17B % ('snr_vs_recalmse', f) for f in (2, 8)], 'algSnrRecalMin', 'algSnrRecalMax', 'q17 SNR-128 minus recalibrated MSE, folds 2 and 8')
put('algRecalShareMax', '%.0f' % (100 * max(load(Q17B % ('recalmse_vs_mse', f))['difference']['diff'] / load(Q17B % ('snr_vs_mse', f))['difference']['diff'] for f in (2, 8))),
    'q17 largest share (percent) of the SNR-128 gain recovered by recalibrating MSE, folds 2 and 8')
rng([Q17B % ('ep_snr_vs_mse', f) for f in (5, 2)], 'algEpisodeSnrMin', 'algEpisodeSnrMax', 'q17 SNR-128 minus MSE, Friends folds resampled by episode')

# ---------------------------------------------------------------- disclosures: results without the outer fold that overlaps the learning-rate pilot, and the secondary metric of Perturb-seq
nf_t, nf_p = load('things/q7/q7_result_no_f0.json')['contrasts'], load('perturb/q8/q8_result_no_f0.json')['contrasts']
for nm, c, src in (('thingsNoFzeroPw', nf_t['pw128 - mse'], 'things pw128'), ('thingsNoFzeroSnr', nf_t['snr128 - mse'], 'things snr128'), ('pertNoFzeroPwCv', nf_p['pw_cv - mse'], 'perturb pw_cv'),
                   ('pertNoFzeroSnrCv', nf_p['snr_cv - mse'], 'perturb snr_cv')):
    put(nm, sg(c['diff']), 'q7/q8 result_no_f0 %s - mse' % src)
log8 = open(POS + '/perturb/q8/q8_analysis.log', encoding='utf-8').read().split('================ variant all')[1].split('EXPLORATORY')[0]
blocks = re.split(r'\n  (?=\w+ - mse)', log8)
for arm, nm in (('pw_cv', 'pertDeltaMetricPwCv'), ('snr_cv', 'pertDeltaMetricSnrCv')):
    b = next(x for x in blocks if x.startswith(arm + ' - mse'))
    m = re.search(r'Pearson delta ([+-][\d.]+) \[([+-][\d.]+), ([+-][\d.]+)\] \(standardised ([+-][\d.]+)\)', b)
    put(nm, sg(float(m.group(1))), 'perturb/q8/q8_analysis.log %s Pearson delta' % arm)
    put(nm + 'Ci', '[%s, %s]' % (sg(float(m.group(2))), sg(float(m.group(3)))), 'perturb/q8/q8_analysis.log %s Pearson delta interval' % arm)
    put(nm + 'Std', sg(float(m.group(4))), 'perturb/q8/q8_analysis.log %s standardised Pearson delta' % arm)
pj = load('perturb/q8/q8_result_all.json')['pooled']
put('pertDeltaMetricPwHundred', sg(pj['pw128']['pearson_delta'] - pj['mse']['pearson_delta']), 'q8_result_all pooled pearson_delta pw128 - mse')
put('pertDeltaMetricPwHundredStd', sg(pj['pw128']['pearson_delta_std'] - pj['mse']['pearson_delta_std']), 'q8_result_all pooled pearson_delta_std pw128 - mse')

# ---------------------------------------------------------------- q17: Algonauts against tuned and metric-matched baselines
q17 = load('q17/q17_summary.json')
NM = {'5': 'Five', '7': 'Seven', '2': 'Two', '8': 'Eight'}
assert q17['best_baseline'] == 'mselr3e4' and q17['reading'] == 'beats_metric_matched_losses'
mn = q17['main']
for f, nm in NM.items():
    put('tbGain%s' % nm, sg(mn[f]['diff']), 'q17_summary main[%s].diff (SNR-128 minus the best tuned baseline)' % f)
    put('tbGainCi%s' % nm, '[%s, %s]' % (sg(mn[f]['ci'][0]), sg(mn[f]['ci'][1])), 'q17_summary main[%s].ci' % f)
dv = [mn[f]['diff'] for f in NM]
rv = [100 * mn[f]['diff'] / mn[f]['baseline_score'] for f in NM]
put('tbGainMin', sg(min(dv)), 'q17 min over folds of SNR-128 minus best baseline')
put('tbGainMax', sg(max(dv)), 'q17 max')
put('tbRelMin', '%.1f' % min(rv), 'q17 min percent of the best-baseline score')
put('tbRelMax', '%.1f' % max(rv), 'q17 max percent')
cv = [q17['snr_minus_corrarm'][a][f]['diff'] for a in ('corr', 'corrmse', 'msecorr') for f in NM]
put('tbCorrMin', sg(min(cv)), 'q17 min over three correlation-loss arms and four folds of SNR-128 minus the arm')
put('tbCorrMax', sg(max(cv)), 'q17 max')
for k, nm in (('pwf_vs_pw', 'tbPwfPw'), ('pwf_vs_snr', 'tbPwfSnr')):
    v = [q17['pwf'][k][f]['diff'] for f in NM]
    put(nm + 'Min', sg(min(v)), 'q17 pwf min %s' % k)
    put(nm + 'Max', sg(max(v)), 'q17 pwf max %s' % k)
sp = [-q17['pwf']['pwf_vs_snr'][f]['diff'] for f in NM]
put('tbSnrPwfLo', sg(min(sp)), 'q17 min over folds of SNR-128 minus full-width PW-128')
put('tbSnrPwfHi', sg(max(sp)), 'q17 max over folds of SNR-128 minus full-width PW-128')
put('tbDevMseBest', '%.4f' % q17['dev_score']['mselr3e4'], 'q17 dev score of MSE at 3e-4')
put('tbDevCorrBest', '%.4f' % max(q17['dev_score'][a] for a in ('corr', 'corrmse', 'msecorr')), 'q17 best dev score of a correlation-loss arm')

# ---------------------------------------------------------------- q16 (pre-specified) and q18 (extended grid, exploratory): tuned baselines on THINGS and Perturb-seq
for tag, fn in (('fair', 'q16/q16_result.json'), ('ext', 'q16/q18_result.json')):
    R = load(fn)
    for ds, dn in (('things', 'Th'), ('perturb', 'Pe')):
        for rd, rn in (('per', 'Per'), ('shared', 'Sh')):
            g = R[ds]['readouts'][rd]['groups']['pooled']
            pre = tag + dn + rn
            for arm, an in (('mse', 'Mse'), ('ridge', 'Ridge'), ('mse_recal', 'Recal'), ('pw_cv', 'Pw'), ('snr_cv', 'Snr'), ('best', 'Best'), ('corr', 'Corr'), ('msecorr', 'Msecorr')):
                put('%sScore%s' % (pre, an), '%.4f' % g['score'][arm], '%s %s %s pooled score %s' % (fn, ds, rd, arm))
            for arm, an in (('mse', 'Mse'), ('ridge', 'Ridge'), ('mse_recal', 'Recal'), ('best', 'Best')):
                d = g['pw_cv_vs'][arm]
                put('%sGain%s' % (pre, an), sg(d['d']), '%s %s %s pw_cv minus %s' % (fn, ds, rd, arm))
                put('%sGain%sCi' % (pre, an), '[%s, %s]' % (sg(d['ci'][0]), sg(d['ci'][1])), '%s %s %s pw_cv minus %s interval' % (fn, ds, rd, arm))
            d = g['vs_mse']['ridge']
            put('%sRidgeMinusMse' % pre, sg(d['d']), '%s %s %s ridge minus mse' % (fn, ds, rd))
fe = load('q16/q16_result.json')
e = fe['things']['readouts']['per']['endpoints']
put('fairThMseLrLow', '%.0f' % (100 * e['mse']['lr_lowest']), 'q16 things per: share of seed-cells of MSE at the lowest learning rate')
put('fairThMseEpochOne', '%.0f' % (100 * e['mse']['epoch_1']), 'q16 things per: share of seed-cells of MSE selecting one epoch')
ee = load('q16/q18_result.json')
hi = [100 * ee[ds]['readouts'][rd]['endpoints'][a]['lr_highest'] for ds in ('things',) for rd in ('per', 'shared') for a in ('mse', 'pw32')]
put('extThLrHighMin', '%.0f' % min(hi), 'q18 things: smallest share at the highest learning rate over MSE and PW-32, both readouts')
put('extThLrHighMax', '%.0f' % max(hi), 'q18 things: largest')
pc = [ee['perturb']['readouts'][rd]['endpoints'][a]['epoch_max'] for rd in ('per', 'shared') for a in ('pw8', 'pw16')]
put('extPeCapMax', '%.0f' % (100 * max(pc)), 'q18 perturb: largest share of PW-8/16 seed-cells at the 600-epoch cap')
for ds, dn in (('things', 'Th'), ('perturb', 'Pe')):
    d1 = [load('q16/q18_result.json')[ds]['readouts'][rd]['groups']['pooled']['score'][a] - load('q16/q16_result.json')[ds]['readouts'][rd]['groups']['pooled']['score'][a] for rd in ('per', 'shared') for a in ('mse', 'pw_cv')]
    put('extShift%sMax' % dn, '%.4f' % max(abs(x) for x in d1), 'largest absolute change of the pooled MSE or PW-cv score from q16 to q18, %s' % ds)

# ---------------------------------------------------------------- Algonauts: SNR-128 against the strongest baseline that was run (plain MSE at the default rate trained 9 epochs, q4a; higher than every q17 baseline on all folds)
st = {}
for f, nm in (('5', 'Five'), ('7', 'Seven'), ('2', 'Two'), ('8', 'Eight')):
    b = load('q4a/snr12_vs_mse9_f%s.json' % f)
    assert b['control']['score'] > q17['score']['mselr3e4'][f]
    st[f] = (b['difference']['diff'], b['difference']['ci95'], b['control']['score'])
    put('tsGain%s' % nm, sg(st[f][0]), 'q4a/snr12_vs_mse9_f%s.json difference.diff' % f)
    put('tsGainCi%s' % nm, '[%s, %s]' % (sg(st[f][1][0]), sg(st[f][1][1])), 'q4a/snr12_vs_mse9_f%s.json ci95' % f)
put('tsGainMin', sg(min(v[0] for v in st.values())), 'q4a snr12_vs_mse9 min over folds')
put('tsGainMax', sg(max(v[0] for v in st.values())), 'q4a snr12_vs_mse9 max over folds')
put('tsRelMin', '%.1f' % min(100 * v[0] / v[2] for v in st.values()), 'q4a snr12_vs_mse9 min percent of the control score')
put('tsRelMax', '%.1f' % max(100 * v[0] / v[2] for v in st.values()), 'q4a snr12_vs_mse9 max percent')
ee = load('q16/q18_result.json')
for rd, rn in (('per', 'Per'), ('shared', 'Sh')):
    put('extThMseUntrained%s' % rn, '%.0f' % (100 * ee['things']['readouts'][rd]['endpoints']['mse']['epoch_1']), 'q18 things %s: share of MSE runs selecting the first epoch value, which is 0 (untrained)' % rd)
    put('extPeMseLow%s' % rn, '%.0f' % (100 * ee['perturb']['readouts'][rd]['endpoints']['mse']['lr_lowest']), 'q18 perturb %s: share of MSE runs at the lowest rate' % rd)
rr = [load('q16/q16_result.json')['things']['readouts'][rd]['groups']['pooled'] for rd in ('per', 'shared')] + [ee['things']['readouts'][rd]['groups']['pooled'] for rd in ('per', 'shared')]
fr = [x['vs_mse']['ridge']['d'] / x['pw_cv_vs']['mse']['d'] for x in rr]
put('thRidgeShareMin', '%.0f' % (100 * min(fr)), 'smallest share of the PW-cv minus MSE gain that ridge reaches (q16 and q18, both readouts)')
put('thRidgeShareMax', '%.0f' % (100 * max(fr)), 'largest share')
for rd, rn in (('per', 'Per'), ('shared', 'Sh')):
    d = load('q16/q16_result.json')['perturb']['readouts'][rd]['groups']['pooled']['vs_mse']['snr_cv']
    put('fairPe%sSnrMse' % rn, sg(d['d']), 'q16 perturb %s snr_cv minus mse' % rd)
    d = ee['perturb']['readouts'][rd]['groups']['pooled']['vs_mse']['snr_cv']
    put('extPe%sSnrMse' % rn, sg(d['d']), 'q18 perturb %s snr_cv minus mse' % rd)

# ---------------------------------------------------------------- q19: linear and banded ridge from the trunk's features on Algonauts
rs = load('ridge/q19_summary.json')
cfg = rs['selected']
names = {'5': 'Five', '7': 'Seven', '2': 'Two', '8': 'Eight'}
sel = load('ridge/server/%s_f5.json' % cfg)
put('rdPca', str(sel['pca']), 'ridge/server/%s_f5.json pca' % cfg)
put('rdDim', str(sel['dim']), 'columns of the selected design')
put('rdDelayLo', sg(sel['delays'][0], 0) if sel['delays'][0] < 0 else str(sel['delays'][0]), 'smallest delay of the selected design')
put('rdDelayHi', str(sel['delays'][-1]), 'largest delay')
tab = load('ridge/server/selected.json')['table']
put('rdNconf', str(len(tab)), 'number of configurations compared on folds 5 and 7')
put('rdDevBest', '%.4f' % tab[cfg], 'mean held-out r of folds 5 and 7, selected configuration')
q17dev = load('q17/q17_summary.json')['score']
put('rdDevMse', '%.4f' % ((q17dev['mselr3e4']['5'] + q17dev['mselr3e4']['7']) / 2), 'same mean, MSE 3e-4')
for short, sn in (('ridge', 'Rd'), ('banded', 'Bd')):
    for f, nm in names.items():
        put('%sScore%s' % (sn.lower(), nm), '%.4f' % rs['scores'][short][f], 'ridge/q19_summary.json scores.%s.%s' % (short, f))
        for cmpname, tag in (('snr_vs_%s' % short, 'Snr'), ('%s_vs_mse3e4' % short, 'Mse')):
            r = rs['comparisons'][cmpname][f]
            put('%s%s%s' % (sn.lower(), tag, nm), sg(r['diff']), 'q19 %s fold %s' % (cmpname, f))
            put('%s%sCi%s' % (sn.lower(), tag, nm), '[%s, %s]' % (sg(r['ci'][0]), sg(r['ci'][1])), 'q19 %s fold %s ci' % (cmpname, f))
    v = [rs['comparisons']['snr_vs_%s' % short][f]['diff'] for f in names]
    put('%sSnrMin' % sn.lower(), sg(min(v)), 'min over folds of SNR-128 minus %s' % short)
    put('%sSnrMax' % sn.lower(), sg(max(v)), 'max over folds')
    d = [-rs['comparisons']['%s_vs_%s' % (short, m)][f]['diff'] for f in names for m in ('mse3e4', 'mse9')]
    assert min(d) > 0, ('a ridge is not below the MSE network somewhere', short, d)
    put('%sBelowMseMin' % sn.lower(), '%.4f' % min(d), '%s below the MSE networks (3e-4 and 9 epochs), smallest over folds' % short)
    put('%sBelowMseMax' % sn.lower(), '%.4f' % max(d), 'largest')
    assert rs['H1_' + short] == 'gain_survives_linear_baseline'
best = {f: max(rs['scores']['ridge'][f], rs['scores']['banded'][f]) for f in names}
v = [load('q17/q17_summary.json')['score']['snr'][f] - best[f] for f in names]
put('linSnrMin', sg(min(v)), 'SNR-128 minus the better of ridge and banded ridge, min over folds')
put('linSnrMax', sg(max(v)), 'max over folds')
put('linRelMin', '%.0f' % min(100 * (load('q17/q17_summary.json')['score']['snr'][f] - best[f]) / best[f] for f in names), 'same, percent of the linear score, min')
put('linRelMax', '%.0f' % max(100 * (load('q17/q17_summary.json')['score']['snr'][f] - best[f]) / best[f] for f in names), 'max')
gb = [rs['scores']['banded'][f] - rs['scores']['ridge'][f] for f in names]
put('bdGainMin', sg(min(gb)), 'banded minus plain ridge, min over folds')
put('bdGainMax', sg(max(gb)), 'max')

sc = load('q17/q17_summary.json')['score']
assert all(best[f] < min(sc[a][f] for a in ('mselr3e4', 'corr', 'corrmse', 'msecorr', 'pw', 'snr')) for f in names), 'a linear baseline is not below every network of the table'
tb = load('ridge/server/selected.json')['table']
put('rdEdgeGain', '%.4f' % (tb[cfg] - tb['p128_E']), 'selected minus p128_E (delays -5..14), mean of folds 5 and 7')

# ---------------------------------------------------------------- write
defaults = ['algTopVar', 'algTopYx', 'algSnrMseMin', 'algSnrMseMax', 'algSnrMseRelMin', 'algSnrMseRelMax', 'thingsPwRel', 'thingsSnrRel', 'pertPwHundred', 'pertPwCvGain', 'pertSnrCvGain']
lines = ['% generated by make_paper_numbers.py -- do not edit; every macro has its source in numbers_provenance.json']
for k in sorted(set(defaults) | set(M)):
    lines.append('\\providecommand{\\%s}{\\textbf{[TBD]}}' % k)
for k in sorted(M):
    lines.append('\\renewcommand{\\%s}{%s}' % (k, M[k]))
open(OUT + '/numbers.tex', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
json.dump(PROV, open(OUT + '/numbers_provenance.json', 'w'), indent=1, ensure_ascii=False)
print(len(M), 'macros')
for k in sorted(M):
    print('  %-22s %s' % (k, M[k]))
