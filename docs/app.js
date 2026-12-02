// Whiten-K interactive companion: all numbers come from docs/data (exported from the paper's figure data).
import { BrainView, loadMesh, colormap, GAIN, ACC, drawLegend } from './brain.js';

const $ = (s, r = document) => r.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const S = (tag, attrs = {}, kids = []) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); (Array.isArray(kids) ? kids : [kids]).forEach((c) => e.append(c)); return e; };
const T = (txt, attrs = {}) => { const e = S('text', attrs); e.textContent = txt; return e; };
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
const sg = (x, d = 4) => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(d);
const tt = $('#tt');
const showTT = (html, e) => { tt.innerHTML = html; tt.style.display = 'block'; tt.style.left = Math.min(e.clientX + 14, innerWidth - 270) + 'px'; tt.style.top = e.clientY + 14 + 'px'; };
const hideTT = () => { tt.style.display = 'none'; };
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

const [R, buf, hemis] = await Promise.all([
  fetch('data/results.json').then((r) => r.json()),
  fetch('data/arrays.bin').then((r) => r.arrayBuffer()),
  loadMesh('data/'),
]);
const arr = {};
for (const k in R.arrays) {
  const m = R.arrays[k], n = m.shape.reduce((a, b) => a * b, 1), raw = new Int16Array(buf, m.offset, n), f = new Float32Array(n);
  for (let i = 0; i < n; i++) f[i] = raw[i] * m.scale;
  arr[k] = f;
}
const ids = R.models.map((m) => m.id), label = (id) => R.models[ids.indexOf(id)].label;
const NF = 4, NS_ = 4, NP = 1000;
// mean over the chosen folds / subjects of one model: Float32Array(1000)
function rAt(id, fold, subj) {
  const mi = ids.indexOf(id), out = new Float32Array(NP);
  const fs = fold === 'all' ? [0, 1, 2, 3] : [fold], ss = subj === 'all' ? [0, 1, 2, 3] : [subj];
  for (const f of fs) for (const s of ss) { const o = ((mi * NF + f) * NS_ + s) * NP; for (let p = 0; p < NP; p++) out[p] += arr.r[o + p]; }
  const c = fs.length * ss.length; for (let p = 0; p < NP; p++) out[p] /= c; return out;
}
const cmGain = colormap(GAIN), cmAcc = colormap(ACC);
const fill = (sel, items) => { sel.innerHTML = ''; items.forEach(([v, t]) => { const o = document.createElement('option'); o.value = v; o.textContent = t; sel.append(o); }); };
const seg = (root, onPick) => root.addEventListener('click', (e) => { const b = e.target.closest('button'); if (!b) return; root.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); onPick(b.dataset.v); });

// ================================================================================================ 1. cortex
const ours = R.models.filter((m) => m.group !== 'baseline'), bases = R.models.filter((m) => m.group === 'baseline');
const modelOpts = [['', '— models —'], ...[...R.models.filter((m) => m.group === 'ours'), ...bases, ...R.models.filter((m) => m.group === 'sweep')].map((m) => [m.id, m.label])].slice(1);
fill($('#selA'), modelOpts); fill($('#selB'), modelOpts);
$('#selA').value = 'snr128'; $('#selB').value = 'mse12';
fill($('#selFold'), [['all', 'mean of the four folds'], ...R.folds.map((f, i) => [i, `fold ${f}: ${R.foldLabel[f]}`])]);
fill($('#selSubj'), [['all', 'mean of the four subjects'], ...R.subjects.map((s, i) => [i, s])]);
const st1 = { mode: 'diff' };
let brain1;
const tip1 = $('#tip1');
function net(p) { return R.netNames[R.net[p]]; }
function updateBrain() {
  if (!brain1) return;
  const fold = $('#selFold').value === 'all' ? 'all' : +$('#selFold').value, subj = $('#selSubj').value === 'all' ? 'all' : +$('#selSubj').value;
  const a = rAt($('#selA').value, fold, subj), b = rAt($('#selB').value, fold, subj), d = new Float32Array(NP);
  for (let p = 0; p < NP; p++) d[p] = a[p] - b[p];
  const diff = st1.mode === 'diff';
  brain1.vals1 = { a, b, d };
  const vmax = diff ? 0.04 : 0.6;
  brain1.setValues(diff ? d : a, diff ? cmGain : cmAcc, diff ? -vmax : 0, vmax);
  drawLegend($('#lg1'), diff ? cmGain : cmAcc);
  $('#lg1lo').textContent = diff ? '−0.04' : '0'; $('#lg1hi').textContent = diff ? '+0.04' : '0.6';
  $('#lblB').style.display = diff ? '' : 'none';
  const ma = mean(a), mb = mean(b);
  $('#stats1').innerHTML = diff ? `mean r ${ma.toFixed(4)} − ${mb.toFixed(4)} = <b class="${ma >= mb ? 'pos' : 'neg'}">${sg(ma - mb)}</b>` : `mean r = <b>${ma.toFixed(4)}</b>`;
  // network bars
  const sums = new Array(7).fill(0), cnt = new Array(7).fill(0), src = diff ? d : a;
  for (let p = 0; p < NP; p++) { sums[R.net[p]] += src[p]; cnt[R.net[p]]++; }
  const vals = sums.map((s, i) => s / cnt[i]), W = 360, H = 190, x0 = 112, lo = diff ? Math.min(0, ...vals) : 0, hi = Math.max(...vals, diff ? 0.0001 : 0.01);
  const X = (v) => x0 + ((v - lo) / (hi - lo)) * (W - x0 - 38);
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  vals.forEach((v, i) => {
    const y = 8 + i * 25;
    svg.append(T(R.netNames[i], { x: 0, y: y + 13, class: 'm' }), S('rect', { x: Math.min(X(0), X(v)), y, width: Math.abs(X(v) - X(0)), height: 17, rx: 3, fill: R.netColors[i] }), T(diff ? sg(v, 4) : v.toFixed(3), { x: X(v) + (v >= 0 ? 5 : -5), y: y + 13, 'text-anchor': v >= 0 ? 'start' : 'end' }));
  });
  svg.append(S('line', { x1: X(0), x2: X(0), y1: 2, y2: H - 4, class: 'zero' }));
  $('#netbars').replaceChildren(svg);
}
function parcelTip(p, e) {
  if (p == null) { tip1.hidden = true; return; }
  const v = brain1.vals1; tip1.hidden = false;
  tip1.innerHTML = `<b>${R.parcelNames[p]}</b><br>${net(p)} network<br>A ${v.a[p].toFixed(3)} · B ${v.b[p].toFixed(3)}<br>A − B <b class="${v.d[p] >= 0 ? 'pos' : 'neg'}">${sg(v.d[p], 3)}</b>`;
}
brain1 = new BrainView($('#v1'), hemis, { onHover: parcelTip });
$('#v1 .loading').remove();
['selA', 'selB', 'selFold', 'selSubj'].forEach((id) => $('#' + id).addEventListener('change', updateBrain));
seg($('#mode'), (v) => { st1.mode = v; updateBrain(); });
$('#chkOutline').addEventListener('change', (e) => brain1.setOutline(e.target.checked));
$('#chkApart').addEventListener('change', (e) => brain1.setApart(e.target.checked));
$('#chkSpin').addEventListener('change', (e) => brain1.setAutoRotate(e.target.checked));
$('#viewBtns').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) brain1.setView(b.dataset.v); });
updateBrain();

// forest plot
let forest = { model: 'snr128', fold: 5 };
$('#forestFold').innerHTML = R.folds.map((f, i) => `<button data-v="${f}" class="${i === 0 ? 'on' : ''}">${R.foldLabel[f]}</button>`).join('');
function drawForest() {
  const g = R.gain[forest.fold][forest.model], order = bases.map((m) => m.id).filter((id) => g[id]);
  const rows = order.map((id) => ({ id, d: g[id][0], lo: g[id][1], hi: g[id][2] }));
  const W = 900, H = 34 + rows.length * 28, x0 = 190, lo = Math.min(0, ...rows.map((r) => r.lo)) - 0.002, hi = Math.max(...rows.map((r) => r.hi)) + 0.002;
  const X = (v) => x0 + ((v - lo) / (hi - lo)) * (W - x0 - 40);
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  for (let v = Math.ceil(lo / 0.01) * 0.01; v <= hi; v += 0.01) svg.append(S('line', { x1: X(v), x2: X(v), y1: 6, y2: H - 22, class: 'grid' }), T(v.toFixed(2), { x: X(v), y: H - 8, 'text-anchor': 'middle', class: 'm' }));
  svg.append(S('line', { x1: X(0), x2: X(0), y1: 6, y2: H - 22, class: 'zero' }));
  const col = forest.model === 'snr128' ? 'var(--snr)' : 'var(--pw)';
  rows.forEach((r, i) => {
    const y = 18 + i * 28;
    svg.append(T(label(r.id), { x: 0, y: y + 4 }), S('line', { x1: X(r.lo), x2: X(r.hi), y1: y, y2: y, stroke: col, 'stroke-width': 3, 'stroke-linecap': 'round' }), S('circle', { cx: X(r.d), cy: y, r: 5, fill: col, stroke: 'var(--panel)', 'stroke-width': 1.5 }), T(sg(r.d, 4), { x: X(r.hi) + 8, y: y + 4, class: 'm' }));
    const hit = S('rect', { x: 0, y: y - 13, width: W, height: 26, fill: 'transparent' });
    hit.addEventListener('pointermove', (e) => showTT(`<b>${label(forest.model)} − ${label(r.id)}</b><br>${sg(r.d, 4)} [${sg(r.lo, 4)}, ${sg(r.hi, 4)}]`, e)); hit.addEventListener('pointerleave', hideTT);
    svg.append(hit);
  });
  $('#forest').replaceChildren(svg);
}
seg($('#forestModel'), (v) => { forest.model = v; drawForest(); });
seg($('#forestFold'), (v) => { forest.fold = +v; drawForest(); });
drawForest();

// ================================================================================================ 2. K sweep
const ks = { ds: 'movie' };
function drawK() {
  const showPW = $('#kPW').checked, showSNR = $('#kSNR').checked, ds = ks.ds;
  const fams = [['pw', 'var(--pw)', showPW], ['snr', 'var(--snr)', showSNR]];
  let Ks, series = {};
  if (ds === 'movie') { Ks = R.ksweep.K; fams.forEach(([f]) => { series[f] = { pooled: Ks.map((_, c) => [mean(R.ksweep.movie[f].map((x) => x[c][0])), mean(R.ksweep.movie[f].map((x) => x[c][1])), mean(R.ksweep.movie[f].map((x) => x[c][2]))]), K: Ks, points: R.ksweep.movie[f] }; }); }
  else { fams.forEach(([f]) => { const o = R.ksweep[ds][f]; series[f] = { pooled: o.pooled, K: o.K, units: o.units }; }); }
  const allK = [...new Set(fams.flatMap(([f]) => series[f].K))].sort((a, b) => a - b);
  const W = 920, H = 360, L = 58, B = 46, Tm = 14, Rm = 20;
  let ymin = 0, ymax = 0;
  fams.forEach(([f]) => { const s = series[f]; (ds === 'movie' ? s.points.flatMap((p) => p.flatMap((v) => [v[1], v[2]])) : [...s.units.flat(), ...s.pooled.flatMap((v) => [v[1], v[2]])]).forEach((v) => { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); }); });
  if (ds !== 'movie') { ymin = Math.max(ymin, -60); ymax = Math.min(ymax, 80); }
  const pad = (ymax - ymin) * 0.08; ymin -= pad; ymax += pad;
  const X = (K) => L + (allK.indexOf(K) + 0.5) / allK.length * (W - L - Rm), Y = (v) => Tm + (1 - (v - ymin) / (ymax - ymin)) * (H - Tm - B);
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  const step = (ymax - ymin) > 40 ? 20 : (ymax - ymin) > 12 ? 5 : 1;
  for (let v = Math.ceil(ymin / step) * step; v <= ymax; v += step) svg.append(S('line', { x1: L, x2: W - Rm, y1: Y(v), y2: Y(v), class: 'grid' }), T(String(v), { x: L - 8, y: Y(v) + 4, 'text-anchor': 'end', class: 'm' }));
  svg.append(S('line', { x1: L, x2: W - Rm, y1: Y(0), y2: Y(0), class: 'zero' }));
  allK.forEach((K) => svg.append(T(String(K), { x: X(K), y: H - 24, 'text-anchor': 'middle', class: 'm' })));
  svg.append(T('number of directions K', { x: (L + W - Rm) / 2, y: H - 4, 'text-anchor': 'middle', class: 'm' }), T('gain over MSE (% of its score)', { x: 14, y: (Tm + H - B) / 2, 'text-anchor': 'middle', class: 'm', transform: `rotate(-90 14 ${(Tm + H - B) / 2})` }));
  fams.filter((f) => f[2]).forEach(([f, c], fi) => {
    const s = series[f], dx = ds === 'movie' ? (fi ? 7 : -7) : 0;
    if (ds !== 'movie') s.units.forEach((u) => svg.append(S('polyline', { points: s.K.map((K, i) => `${X(K)},${Y(Math.max(ymin, Math.min(ymax, u[i])))}`).join(' '), fill: 'none', stroke: c, 'stroke-width': 1, opacity: 0.16 })));
    if (ds === 'movie') s.points.forEach((p, fo) => p.forEach((v, i) => { const x = X(s.K[i]) + dx + (fo - 1.5) * 3.2; svg.append(S('line', { x1: x, x2: x, y1: Y(v[1]), y2: Y(v[2]), stroke: c, opacity: 0.35, 'stroke-width': 1.3 }), S('circle', { cx: x, cy: Y(v[0]), r: 2.7, fill: c, opacity: 0.8 })); }));
    if (ds !== 'movie') svg.append(S('polygon', { points: [...s.K.map((K, i) => `${X(K)},${Y(s.pooled[i][2])}`), ...s.K.map((K, i) => [X(K), Y(s.pooled[i][1])]).reverse().map((p) => p.join(','))].join(' '), fill: c, opacity: 0.18 }));
    svg.append(S('polyline', { points: s.K.map((K, i) => `${X(K) + dx * 0},${Y(s.pooled[i][0])}`).join(' '), fill: 'none', stroke: c, 'stroke-width': 2.6 }));
    s.K.forEach((K, i) => { const v = s.pooled[i], dot = S('circle', { cx: X(K), cy: Y(v[0]), r: 5.5, fill: c, stroke: 'var(--panel)', 'stroke-width': 1.6 }); dot.addEventListener('pointermove', (e) => showTT(`<b>${f === 'pw' ? 'PW' : 'SNR'}-${K}</b><br>${v[0].toFixed(2)} % [${v[1].toFixed(2)}, ${v[2].toFixed(2)}]${ds === 'movie' ? '<br>mean of four folds' : ''}`, e)); dot.addEventListener('pointerleave', hideTT); svg.append(dot); });
  });
  $('#kchart').replaceChildren(svg);
  $('#knote').textContent = { movie: 'Four held-out folds (two never used for any choice). K = 128 was fixed on the development folds; the line is the mean of the four folds, and each fold is shown with its own interval.', things: 'Eight subject-and-target cells pooled into one gain per K; with equal tuning, ridge regression on the features beats the MSE network here, so a gain over MSE alone overstates the case.', perturb: 'Pseudo-bulk Perturb-seq, cell lines as units. The paper finds a small gain only for the PW basis, not distinguishable from a recalibrated MSE under one of two readouts.' }[ds];
}
seg($('#dsTabs'), (v) => { ks.ds = v; drawK(); });
['kPW', 'kSNR'].forEach((id) => $('#' + id).addEventListener('change', drawK));
drawK();

// ================================================================================================ 3. directions
const dirs = { basis: 'snr', k: 0, subj: 0 };
fill($('#dirSubj'), R.subjects.map((s, i) => [i, s]));
const brain2 = new BrainView($('#v2'), hemis, { autoRotate: true });
$('#v2 .loading').remove(); brain2.setOutline(false);
function updateDir() {
  const a = arr[dirs.basis === 'snr' ? 'snr_pattern' : 'pca_comp'], v = new Float32Array(NP);
  for (let p = 0; p < NP; p++) v[p] = a[(dirs.subj * NP + p) * 8 + dirs.k];
  const s = [...v].map(Math.abs).sort((x, y) => x - y)[Math.floor(0.98 * NP)] || 1;
  brain2.setValues(v, cmGain, -s, s); drawLegend($('#lg2'), cmGain);
  $('#dirIdx').textContent = String(dirs.k + 1);
  $('#dirTitle').textContent = `${dirs.basis === 'snr' ? 'SNR' : 'PC'} direction ${dirs.k + 1}`;
}
seg($('#basis'), (v) => { dirs.basis = v; updateDir(); drawSpec(); });
$('#dirK').addEventListener('input', (e) => { dirs.k = +e.target.value - 1; updateDir(); });
$('#dirSubj').addEventListener('change', (e) => { dirs.subj = +e.target.value; updateDir(); drawSpec(); });
function drawSpec() {
  const ev = R.spectra.pca_ev[dirs.subj], mu = R.spectra.snr_mu[dirs.subj], K = +$('#kSlider').value;
  const W = 420, H = 190, L = 40, B = 30, Tm = 8, Rm = 10, nmax = 512;
  const ly = (v) => Math.log10(v), pts = (a, norm) => a.slice(0, nmax).map((v, i) => [i + 1, v / norm]);
  const A = pts(ev, ev[0]), Bm = pts(mu, mu[0]), lo = -3.2, hi = 0.05;
  const X = (k) => L + (Math.log10(k) / Math.log10(nmax)) * (W - L - Rm), Y = (v) => Tm + (1 - (ly(Math.max(v, 1e-4)) - lo) / (hi - lo)) * (H - Tm - B);
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  svg.append(S('rect', { x: L, y: Tm, width: X(K) - L, height: H - Tm - B, fill: 'var(--accent)', opacity: 0.1 }));
  [1, 10, 100].forEach((k) => svg.append(S('line', { x1: X(k), x2: X(k), y1: Tm, y2: H - B, class: 'grid' }), T(String(k), { x: X(k), y: H - 14, 'text-anchor': 'middle', class: 'm' })));
  svg.append(T('512', { x: X(512), y: H - 14, 'text-anchor': 'middle', class: 'm' }));
  [-1, -2, -3].forEach((e) => svg.append(S('line', { x1: L, x2: W - Rm, y1: Y(10 ** e), y2: Y(10 ** e), class: 'grid' }), T('10' + ['⁻¹', '⁻²', '⁻³'][-e - 1], { x: L - 5, y: Y(10 ** e) + 4, 'text-anchor': 'end', class: 'm' })));
  const line = (p, c, w) => S('polyline', { points: p.map(([k, v]) => `${X(k)},${Y(v)}`).join(' '), fill: 'none', stroke: c, 'stroke-width': w });
  svg.append(line(A, 'var(--pw)', dirs.basis === 'pca' ? 3 : 1.6), line(Bm, 'var(--snr)', dirs.basis === 'snr' ? 3 : 1.6), S('line', { x1: X(K), x2: X(K), y1: Tm, y2: H - B, stroke: 'var(--ink)', 'stroke-dasharray': '4 3' }));
  svg.append(T('rank', { x: (L + W - Rm) / 2, y: H - 1, 'text-anchor': 'middle', class: 'm' }), T('blue: principal-component eigenvalue · red: SNR μ · both relative to the first', { x: L + 2, y: H - 30, class: 'm', style: 'font-size:9.5px' }));
  $('#spec').replaceChildren(svg);
  $('#specK').textContent = String(K);
}
$('#kSlider').addEventListener('input', drawSpec);
updateDir(); drawSpec();

// ================================================================================================ 4. width-limited surrogate
function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6d2b79f5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
const Q = 40;
function pgState() {
  const spec = $('#pgSpec').value, a = +$('#pgA').value, prof = $('#pgProf').value, d = +$('#pgD').value, K = +$('#pgK').value;
  const real = R.spectra.pca_ev[0].slice(0, Q), lam = Array.from({ length: Q }, (_, k) => spec === 'real' ? real[k] / real[0] : (k + 1) ** -a);
  const rnd = rng(7), rho = Array.from({ length: Q }, (_, k) => prof === 'decay' ? 0.05 + 0.85 * Math.exp(-k / 11) : prof === 'bump' ? 0.12 + 0.72 * Math.exp(-(((k - 13) / 6.5) ** 2)) : prof === 'flat' ? 0.45 : 0.1 + 0.7 * rnd());
  const byMSE = [...Array(Q).keys()].sort((i, j) => rho[j] ** 2 * lam[j] - rho[i] ** 2 * lam[i]).slice(0, d);
  const byPW = [...Array(Math.min(K, Q)).keys()].sort((i, j) => rho[j] ** 2 - rho[i] ** 2).slice(0, Math.min(d, K));
  const score = (set) => set.reduce((s, k) => s + rho[k], 0) / Q;
  const gm = lam.map((l, k) => rho[k] ** 2 * l), gp = lam.map((l, k) => (k < K ? rho[k] ** 2 / l : 0)), sm = gm.reduce((x, y) => x + y, 0), sp = gp.reduce((x, y) => x + y, 0);
  return { lam, rho, byMSE: new Set(byMSE), byPW: new Set(byPW), sM: score(byMSE), sP: score(byPW), gm: gm.map((v) => v / sm), gp: gp.map((v) => v / sp), d, K };
}
function drawPG() {
  const P = pgState(), W = 640, rowH = 92, H = 3 * rowH + 56, L = 70, Rm = 10, bw = (W - L - Rm) / Q;
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` }), X = (k) => L + k * bw;
  const rowsT = [['variance λ', 0], ['predictability ρ', 1], ['gradient share', 2]];
  rowsT.forEach(([t, r]) => svg.append(T(t, { x: 0, y: 14 + r * rowH + 24, class: 'm' })));
  const lmax = 1, Yl = (v) => 8 + (1 - Math.log10(Math.max(v, 1e-3) / 1e-3) / 3) * (rowH - 28);
  P.lam.forEach((v, k) => svg.append(S('rect', { x: X(k) + 1, y: Yl(v), width: bw - 2, height: 8 + (rowH - 28) - Yl(v), fill: 'var(--muted)', opacity: 0.55 })));
  P.rho.forEach((v, k) => {
    const y0 = rowH + 8, h = (rowH - 28) * v, both = P.byMSE.has(k) && P.byPW.has(k);
    svg.append(S('rect', { x: X(k) + 1, y: y0 + (rowH - 28) - h, width: bw - 2, height: h, fill: 'var(--muted)', opacity: 0.3 }));
    if (P.byMSE.has(k)) svg.append(S('rect', { x: X(k) + 1, y: y0 + (rowH - 28) - h, width: (bw - 2) / 2, height: h, fill: 'var(--mse)' }));
    if (P.byPW.has(k)) svg.append(S('rect', { x: X(k) + 1 + (both || P.byMSE.has(k) ? (bw - 2) / 2 : 0), y: y0 + (rowH - 28) - h, width: P.byMSE.has(k) ? (bw - 2) / 2 : bw - 2, height: h, fill: 'var(--pw)' }));
  });
  const gmax = Math.max(...P.gm, ...P.gp), y2 = 2 * rowH + 8, hh = rowH - 28, Yg = (v) => y2 + hh - (v / gmax) * hh;
  const path = (a) => a.map((v, k) => `${X(k) + bw / 2},${Yg(v)}`).join(' ');
  svg.append(S('polyline', { points: path(P.gm), fill: 'none', stroke: 'var(--mse)', 'stroke-width': 2.4 }), S('polyline', { points: path(P.gp), fill: 'none', stroke: 'var(--pw)', 'stroke-width': 2.4 }));
  svg.append(S('line', { x1: X(Math.min(P.K, Q)), x2: X(Math.min(P.K, Q)), y1: 6, y2: 3 * rowH - 18, stroke: 'var(--pw)', 'stroke-dasharray': '4 3', opacity: 0.8 }), T('K', { x: X(Math.min(P.K, Q)) + 3, y: 14, fill: 'var(--pw)' }));
  [1, 10, 20, 30, 40].forEach((k) => svg.append(T(String(k), { x: X(k - 1) + bw / 2, y: H - 22, 'text-anchor': 'middle', class: 'm' })));
  svg.append(T('direction rank k', { x: (L + W) / 2, y: H - 6, 'text-anchor': 'middle', class: 'm' }));
  svg.append(S('rect', { x: L, y: H - 46, width: 10, height: 10, fill: 'var(--mse)' }), T('kept by MSE', { x: L + 15, y: H - 37 }), S('rect', { x: L + 110, y: H - 46, width: 10, height: 10, fill: 'var(--pw)' }), T('kept by PW-K', { x: L + 125, y: H - 37 }));
  $('#pg').replaceChildren(svg);
  $('#aVal').textContent = (+$('#pgA').value).toFixed(2); $('#dVal').textContent = String(P.d); $('#kVal').textContent = String(P.K);
  $('#lblA').style.display = $('#pgSpec').value === 'pow' ? '' : 'none';
  const dd = P.sP - P.sM;
  $('#pgOut').innerHTML = `<dt>surrogate score, MSE</dt><dd>${P.sM.toFixed(3)}</dd><dt>surrogate score, PW-K</dt><dd>${P.sP.toFixed(3)}</dd><dt>difference</dt><dd class="${dd >= 0 ? 'pos' : 'neg'}"><b>${sg(dd, 3)}</b></dd><dt>directions kept by both</dt><dd>${[...P.byMSE].filter((k) => P.byPW.has(k)).length} of ${P.d}</dd>`;
  $('#pgnote').textContent = 'Score = mean predictability ρ of the kept directions over all 40 (an unkept direction contributes 0). Gradient share: ρ²λ for MSE, ρ²/λ for PW-K (Proposition 2).';
}
['pgSpec', 'pgA', 'pgProf', 'pgD', 'pgK'].forEach((id) => $('#' + id).addEventListener('input', drawPG));
drawPG();

// ================================================================================================ 5. time series
const tsx = { run: 0, parcel: 0 };
fill($('#tsParcel'), R.ts.parcels.map((p, i) => [i, `${R.parcelNames[p]} (r = ${R.ts.r[i].toFixed(2)})`]));
function corr(a, b) { const ma = mean(a), mb = mean(b); let sab = 0, saa = 0, sbb = 0; for (let i = 0; i < a.length; i++) { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; } return sab / Math.sqrt(saa * sbb); }
function drawTS() {
  const run = R.ts.runs[tsx.run], y = run.y.map((r) => r[tsx.parcel]), s = run.snr.map((r) => r[tsx.parcel]), m = run.mse.map((r) => r[tsx.parcel]), n = y.length;
  const W = 920, H = 300, L = 40, B = 30, Tm = 10, Rm = 14, all = [...y, ...s, ...m], lo = Math.min(...all), hi = Math.max(...all);
  const X = (i) => L + (i / (n - 1)) * (W - L - Rm), Y = (v) => Tm + (1 - (v - lo) / (hi - lo)) * (H - Tm - B);
  const svg = S('svg', { viewBox: `0 0 ${W} ${H}` });
  for (let v = Math.ceil(lo); v <= hi; v += 1) svg.append(S('line', { x1: L, x2: W - Rm, y1: Y(v), y2: Y(v), class: v === 0 ? 'zero' : 'grid' }), T(String(v), { x: L - 6, y: Y(v) + 4, 'text-anchor': 'end', class: 'm' }));
  const line = (a, c, w, o = 1) => S('polyline', { points: a.map((v, i) => `${X(i)},${Y(v)}`).join(' '), fill: 'none', stroke: c, 'stroke-width': w, opacity: o, 'stroke-linejoin': 'round' });
  svg.append(line(y, 'var(--muted)', 1.6, 0.9));
  if ($('#tsMSE').checked) svg.append(line(m, 'var(--mse)', 2.1));
  if ($('#tsSNR').checked) svg.append(line(s, 'var(--snr)', 2.1));
  [0, 100, 200, 300, 400].filter((i) => i < n).forEach((i) => svg.append(T(String(i), { x: X(i), y: H - 12, 'text-anchor': 'middle', class: 'm' })));
  svg.append(T('time (TR = 1.49 s)', { x: (L + W) / 2, y: H - 0, 'text-anchor': 'middle', class: 'm' }), T('z-scored response', { x: 12, y: H / 2, 'text-anchor': 'middle', class: 'm', transform: `rotate(-90 12 ${H / 2})` }));
  $('#tsplot').replaceChildren(svg);
  $('#tsnote').innerHTML = `Correlation with the response over this half: SNR-128 <b>${corr(s, y).toFixed(3)}</b>, MSE <b>${corr(m, y).toFixed(3)}</b> · ${n} time points. The value in the menu is the correlation of SNR-128 over the whole fold.`;
}
seg($('#tsRun'), (v) => { tsx.run = +v; drawTS(); });
$('#tsParcel').addEventListener('change', (e) => { tsx.parcel = +e.target.value; drawTS(); });
['tsMSE', 'tsSNR'].forEach((id) => $('#' + id).addEventListener('change', drawTS));
drawTS();
window.__ready = true;
