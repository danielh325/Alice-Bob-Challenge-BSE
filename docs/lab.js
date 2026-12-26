import { grow, wave, levels, photons, parity, wigner, lifetime, KAPPA_A } from './physics.js';
import { bitFlip, bitFlipHeat } from './rates.js';
import { Surface } from './surface.js';

const $ = (id) => document.getElementById(id);
const grid = { nx: 141, np: 101, xMax: 4.4, pMax: 3.1 };
const STEPS = 110, END = 6; // microseconds
const times = Array.from({ length: STEPS + 1 }, (_, i) => END * (i / STEPS) ** 2.2); // more frames early, while it grows
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

let surface = null;
try { surface = new Surface($('surface'), grid); } catch (e) { console.warn(e.message); $('surface').hidden = true; $('fallback').hidden = false; }

const state = { alpha: 2.1, step: 0, run: null, maps: [], shown: new Float32Array(grid.nx * grid.np), side: 0, playing: 0, tally: [0, 0] };

const number = (v, d) => v.toLocaleString('en', { minimumFractionDigits: d, maximumFractionDigits: d });
function duration(us) {
  const [v, unit] = us >= 1e6 ? [us / 1e6, us / 1e6 >= .95 && us / 1e6 < 1.05 ? 'second' : 'seconds'] : us >= 1e3 ? [us / 1e3, 'ms'] : [us, 'µs'];
  return `${v >= 100 ? Math.round(v) : v >= 10 ? number(v, 0) : number(v, 1)} ${unit}`;
}
const phaseLife = (a) => 1 / (2 * KAPPA_A * a * a);
const fill = (input) => input.style.setProperty('--at', `${(input.value - input.min) / (input.max - input.min) * 100}%`);

function mapAt(step) {
  return state.maps[step] ??= wigner(state.run.frames[step], state.run.N, grid);
}
let queued = 0;
const redraw = () => { queued ||= requestAnimationFrame(() => { queued = 0; surface?.draw(); placeTags(); }); };

function placeTags() {
  if (!surface) return;
  const put = (id, x, h, on) => {
    const el = $(id), [l, t] = surface.project(x, 0, h);
    el.style.transform = `translate(${l}px, ${t - 42}px) translate(-50%, -100%)`; el.classList.toggle('on', on);
  };
  const mid = (grid.np >> 1) * grid.nx, peak = (x) => state.shown[mid + Math.round((x + grid.xMax) / (2 * grid.xMax) * (grid.nx - 1))];
  const l = peak(-state.alpha), r = peak(state.alpha), stripes = state.side ? 0 : parity(state.run.frames[state.step], state.run.N), wide = state.alpha > 1.25;
  put('tag-left', -state.alpha, l, wide && l > .35); put('tag-right', state.alpha, r, wide && r > .35);
  put('tag-mid', 0, Math.max(peak(0), .1), wide && l > .35 && stripes > .3);
}

function readouts(rho, N) {
  $('r-photons').textContent = number(photons(rho, N), 1);
  $('r-stripes').textContent = `${Math.round(Math.max(0, state.side ? 0 : parity(rho, N)) * 100)}%`;
}
function say() {
  const t = times[state.step], p = parity(state.run.frames[state.step], state.run.N);
  $('status').textContent = state.side ? `It is wave ${state.side < 0 ? 1 : 2}. Looking ended the superposition. Your looks so far: ${state.tally[0]} for wave 1, ${state.tally[1]} for wave 2.`
    : state.step === 0 ? 'The memory is empty: one hill in the middle.'
    : t < .35 ? 'Photons arrive in pairs, and the hill splits in two.'
    : p > .4 ? 'Both waves at once. Now single photons start to leak out.'
    : p > .06 ? 'Each lost photon flips the stripes, so they wash out.' : 'The stripes are gone. What is left is only a coin toss between two waves.';
}
function show(step) {
  state.step = step; state.side = 0; $('measure').textContent = 'Which wave is it?';
  state.shown = mapAt(step);
  surface?.setHeights(state.shown); redraw();
  readouts(state.run.frames[step], state.run.N);
  $('time').value = step; fill($('time'));
  $('time-out').textContent = `${number(times[step], 2)} µs`; say();
}
function setAlpha(a, keepStep = true) {
  state.alpha = a; state.run = grow(a, times.slice(1));
  const N = state.run.N, empty = new Float64Array(N * N); empty[0] = 1;
  state.run.frames.unshift(empty); state.maps = [];
  $('size').value = a; fill($('size')); $('size-out').textContent = `${number(a * a, 1)} photons`;
  $('l-bit').textContent = duration(lifetime(bitFlip, a)); $('l-phase').textContent = duration(phaseLife(a));
  $('l-heat').textContent = a <= 2.1 ? duration(lifetime(bitFlipHeat, a)) : 'not computed';
  chartMark();
  if (keepStep) show(state.step);
}

function stop() { cancelAnimationFrame(state.playing); state.playing = 0; $('play').textContent = 'Grow it'; }
function play() {
  if (state.playing) return stop();
  let from = state.step >= STEPS || state.side ? 0 : state.step, start = 0;
  $('play').textContent = 'Pause';
  const tick = (now) => {
    start ||= now;
    const step = Math.min(STEPS, from + Math.floor((now - start) / 55));
    if (step !== state.step || state.side) show(step);
    if (step < STEPS) state.playing = requestAnimationFrame(tick); else stop();
  };
  state.playing = requestAnimationFrame(tick);
}
function measure() {
  stop();
  if (state.side || state.step < 45) show(Math.max(state.step, 60)); // looking used the last cat up, so start from a fresh, finished one
  state.side = Math.random() < .5 ? -1 : 1;
  state.tally[state.side < 0 ? 0 : 1]++;
  $('measure').textContent = 'Try a new cat';
  const N = levels(state.alpha), one = wave(state.side * state.alpha, N), from = state.shown.slice(), to = wigner(one, N, grid), begin = performance.now();
  readouts(one, N); say();
  const tick = (now) => {
    const u = calm ? 1 : Math.min(1, (now - begin) / 450), e = 1 - (1 - u) ** 3;
    state.shown = to.map((v, i) => from[i] + (v - from[i]) * e);
    surface?.setHeights(state.shown); surface?.draw(); placeTags();
    if (u < 1 && state.side) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ---- chart -------------------------------------------------------------
const box = { l: 66, r: 700, t: 14, b: 350 }, X = [0.5, 6.5], Y = [0, 8]; // photons; powers of ten in us
const cx = (a) => box.l + (a * a - X[0]) / (X[1] - X[0]) * (box.r - box.l), cy = (us) => box.b - (Math.log10(us) - Y[0]) / (Y[1] - Y[0]) * (box.b - box.t);
function chart() {
  const path = (pts) => pts.map(([a, t], i) => `${i ? 'L' : 'M'}${cx(a).toFixed(1)} ${cy(t).toFixed(1)}`).join('');
  const phase = Array.from({ length: 30 }, (_, i) => .8 + i * 1.7 / 29).map((a) => [a, phaseLife(a)]);
  $('chart').innerHTML = [[0, '1 µs'], [3, '1 ms'], [6, '1 s']].map(([p, s]) => `<line x1="${box.l}" x2="${box.r}" y1="${cy(10 ** p)}" y2="${cy(10 ** p)}" stroke="var(--line)"/><text x="${box.l - 12}" y="${cy(10 ** p) + 5}" text-anchor="end">${s}</text>`).join('')
    + [1, 2, 3, 4, 5, 6].map((n) => `<text x="${cx(Math.sqrt(n))}" y="${box.b + 26}" text-anchor="middle">${n}</text>`).join('')
    + `<text x="${box.r}" y="${box.b + 48}" text-anchor="end">photons in the cat</text>
    <path d="${path(bitFlipHeat)}" fill="none" stroke="#8b909c" stroke-width="2.5" stroke-dasharray="2 6" stroke-linecap="round"/>
    <path d="${path(phase)}" fill="none" stroke="var(--phase)" stroke-width="3" stroke-linecap="round"/>
    <path d="${path(bitFlip)}" fill="none" stroke="var(--bit)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <text class="name" x="${cx(1.72)}" y="${cy(1.6e6)}" text-anchor="end" style="fill:var(--bit)">Bit flips</text>
    <text class="name" x="${cx(2.12)}" y="${cy(900)}" >With stray heat</text>
    <text class="name" x="${cx(2.12)}" y="${cy(4.2)}" style="fill:var(--phase)">Phase flips</text>
    <g id="mark"><line y1="${box.t}" y2="${box.b}" stroke="var(--ink)" stroke-width="1.5"/><circle r="7" fill="var(--bit)" stroke="#fff" stroke-width="2"/><circle r="7" fill="var(--phase)" stroke="#fff" stroke-width="2"/></g>`;
}
function chartMark() {
  const m = $('mark'); if (!m) return;
  const x = cx(state.alpha), [line, bit, phase] = m.children;
  line.setAttribute('x1', x); line.setAttribute('x2', x);
  bit.setAttribute('cx', x); bit.setAttribute('cy', cy(lifetime(bitFlip, state.alpha))); phase.setAttribute('cx', x); phase.setAttribute('cy', cy(phaseLife(state.alpha)));
}

// ---- input -------------------------------------------------------------
$('time').addEventListener('input', (e) => { stop(); show(+e.target.value); });
$('size').addEventListener('input', (e) => setAlpha(+e.target.value));
$('play').addEventListener('click', play);
$('measure').addEventListener('click', measure);
let drag = null;
$('surface').addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; e.target.setPointerCapture(e.pointerId); });
$('surface').addEventListener('pointermove', (e) => { if (drag) { turn((e.clientX - drag[0]) * .006, (e.clientY - drag[1]) * -.005); drag = [e.clientX, e.clientY]; } });
for (const t of ['pointerup', 'pointercancel']) $('surface').addEventListener(t, () => { drag = null; });
$('surface').addEventListener('keydown', (e) => { const k = { ArrowLeft: [-.1, 0], ArrowRight: [.1, 0], ArrowUp: [0, .08], ArrowDown: [0, -.08] }[e.key]; if (k) { e.preventDefault(); turn(...k); } });
function turn(dy, dp) { if (!surface) return; surface.yaw += dy; surface.pitch = Math.min(1.5, Math.max(.35, surface.pitch + dp)); redraw(); }
const pick = (e) => { const r = $('chart').getBoundingClientRect(), x = (e.clientX - r.left) / r.width * 720, n = X[0] + (x - box.l) / (box.r - box.l) * (X[1] - X[0]); setAlpha(Math.min(2.5, Math.max(.8, Math.round(Math.sqrt(Math.max(n, .01)) * 20) / 20))); };
$('chart').addEventListener('pointerdown', (e) => { e.currentTarget.setPointerCapture(e.pointerId); pick(e); });
$('chart').addEventListener('pointermove', (e) => { if (e.buttons) pick(e); });
const layout = () => { if (surface) { surface.shift = innerWidth > 1000 ? .3 : 0; redraw(); } };
addEventListener('resize', layout);

chart(); setAlpha(2.1, false); layout();
if (calm || location.hash === '#still') show(62); else { show(0); setTimeout(play, 500); }
