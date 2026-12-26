// node --test docs/
import test from 'node:test';
import assert from 'node:assert/strict';
import { grow, photons, parity, wigner, wave, levels, lifetime, KAPPA_A } from './physics.js';
import { bitFlip } from './rates.js';
const near = (a, b, tol, msg) => assert.ok(Math.abs(a - b) < tol, `${msg}: ${a} vs ${b}`);
const grid = { nx: 121, np: 121, xMax: 6, pMax: 6 };

test('without loss the memory settles at alpha^2 tanh(alpha^2), as in GUIDE.md', () => {
  const { N, frames } = grow(2.1, [3], 0);
  near(photons(frames[0], N), 4.4087, 5e-4, 'photons');
  near(parity(frames[0], N), 1, 1e-9, 'parity');
});
test('stripes fade at 2 kappa_a alpha^2', () => {
  const { N, frames } = grow(2.1, [1.5, 3]);
  near(-Math.log(parity(frames[1], N) / parity(frames[0], N)) / 1.5, 2 * KAPPA_A * 2.1 ** 2, 0.005, 'rate');
});
test('probability is conserved and never negative', () => {
  const { N, frames } = grow(2.5, [0.1, 1]);
  for (const f of frames) {
    let tr = 0;
    for (let n = 0; n < N; n++) { tr += f[n * N + n]; assert.ok(f[n * N + n] > -1e-9); }
    near(tr, 1, 1e-6, 'trace');
  }
});
test('the Wigner map integrates to 1, equals parity at the centre and matches the formula for one wave', () => {
  const { N, frames } = grow(1.6, [0.8]), w = wigner(frames[0], N, grid), d = 12 / 120;
  near(w.reduce((a, b) => a + b) * d * d * 2 / Math.PI, 1, 2e-3, 'integral');
  near(w[60 * 121 + 60], parity(frames[0], N), 1e-5, 'centre');
  const one = wigner(wave(1.5, 30), 30, grid);
  for (const [c, r] of [[75, 60], [80, 66], [60, 60]]) {
    const x = -6 + c * d, p = -6 + r * d;
    near(one[r * 121 + c], Math.exp(-2 * ((x - 1.5) ** 2 + p * p)), 1e-4, 'coherent');
  }
});
test('the top photon level stays empty over the slider range', () => {
  for (const a of [0.8, 1.6, 2.5]) { const { N, frames } = grow(a, [0.3, 2]); for (const f of frames) assert.ok(f[N * N - 1] < 1e-4 && f[N * N - N - 2] < 1e-3, `alpha ${a}`); }
  assert.ok(levels(2.5) < 30);
});
test('lifetimes pass through the computed points', () => near(lifetime(bitFlip, 2.1) / 1e6, 2.6, 0.01, 'T'));
