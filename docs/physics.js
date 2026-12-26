// One-mode cat qubit: a memory that gains and loses photons in pairs, plus slow single-photon loss.
// Everything stays real because alpha is real, so a density matrix is a plain Float64Array of size N*N.
export const KAPPA2 = 5.627501087839128;    // two-photon rate, rad/us (4 g2^2 / kappa_b)
export const KAPPA_A = 0.058433623356770145; // single-photon loss, rad/us

/** Photon levels to keep for a cat of size alpha. */
export const levels = (alpha) => Math.ceil(alpha * alpha + 5 * alpha + 7);

export function vacuum(N) {
  const rho = new Float64Array(N * N);
  rho[0] = 1;
  return rho;
}

/** The single wave |alpha>, as a density matrix. */
export function wave(alpha, N) {
  const c = new Float64Array(N);
  c[0] = Math.exp(-alpha * alpha / 2);
  for (let n = 1; n < N; n++) c[n] = c[n - 1] * alpha / Math.sqrt(n);
  const rho = new Float64Array(N * N);
  for (let n = 0; n < N; n++) for (let m = 0; m < N; m++) rho[n * N + m] = c[n] * c[m];
  return rho;
}

/** out = d(rho)/dt. Only entries with n + m even are touched: vacuum never leaves that block. */
function rate(rho, out, N, c, ka, root) {
  for (let n = 0; n < N; n++) {
    for (let m = n; m < N; m += 2) {
      const i = n * N + m;
      let v = -(0.5 * KAPPA2 * (n * (n - 1) + m * (m - 1)) + 0.5 * ka * (n + m)) * rho[i];
      const upN = n + 2 < N, upM = m + 2 < N;
      if (upN && upM) v += KAPPA2 * root[n] * root[m] * rho[i + 2 * N + 2];
      let drive = 0;
      if (n > 1) drive += root[n - 2] * rho[i - 2 * N];
      if (upN) drive -= root[n] * rho[i + 2 * N];
      if (m > 1) drive += root[m - 2] * rho[i - 2];
      if (upM) drive -= root[m] * rho[i + 2];
      v += 0.5 * KAPPA2 * c * drive;
      if (n + 1 < N && m + 1 < N) v += ka * Math.sqrt((n + 1) * (m + 1)) * rho[i + N + 1];
      out[i] = v;
      out[m * N + n] = v;
    }
  }
}

/** Grow a cat from an empty memory. Returns one density matrix per time in `times` (us, ascending). */
export function grow(alpha, times, ka = KAPPA_A) {
  const N = levels(alpha), c = alpha * alpha, size = N * N;
  const root = Float64Array.from({ length: N }, (_, n) => Math.sqrt((n + 1) * (n + 2)));
  const maxStep = 1.6 / (KAPPA2 * N * (N - 1)); // the fastest decay sets the largest stable step
  let rho = vacuum(N), t = 0;
  const k = [0, 1, 2, 3].map(() => new Float64Array(size)), tmp = new Float64Array(size), frames = [];
  for (const target of times) {
    const steps = Math.ceil((target - t) / maxStep), dt = steps ? (target - t) / steps : 0;
    for (let s = 0; s < steps; s++) {
      rate(rho, k[0], N, c, ka, root);
      for (let i = 0; i < size; i++) tmp[i] = rho[i] + 0.5 * dt * k[0][i];
      rate(tmp, k[1], N, c, ka, root);
      for (let i = 0; i < size; i++) tmp[i] = rho[i] + 0.5 * dt * k[1][i];
      rate(tmp, k[2], N, c, ka, root);
      for (let i = 0; i < size; i++) tmp[i] = rho[i] + dt * k[2][i];
      rate(tmp, k[3], N, c, ka, root);
      for (let i = 0; i < size; i++) rho[i] += dt / 6 * (k[0][i] + 2 * k[1][i] + 2 * k[2][i] + k[3][i]);
    }
    t = target;
    frames.push(rho.slice());
  }
  return { N, frames };
}

export function photons(rho, N) {
  let s = 0;
  for (let n = 1; n < N; n++) s += n * rho[n * N + n];
  return s;
}

/** +1 when the photon number is surely even, 0 when the superposition is gone. */
export function parity(rho, N) {
  let s = 0;
  for (let n = 0; n < N; n++) s += (n % 2 ? -1 : 1) * rho[n * N + n];
  return s;
}

/** Wigner map on a grid x columns by p rows, scaled so that values run from -1 to 1. */
export function wigner(rho, N, { nx, np, xMax, pMax }, out = new Float32Array(nx * np)) {
  const re = new Float64Array(N), im = new Float64Array(N);
  const sq = Float64Array.from({ length: N + 1 }, (_, n) => Math.sqrt(n));
  for (let row = 0; row <= (np - 1) / 2; row++) {
    const p = -pMax + (2 * pMax * row) / (np - 1);
    for (let col = 0; col < nx; col++) {
      const x = -xMax + (2 * xMax * col) / (nx - 1);
      // W_mn built level by level, the same recursion QuTiP uses
      re[0] = Math.exp(-2 * (x * x + p * p)); im[0] = 0;
      let w = rho[0] * re[0];
      for (let n = 1; n < N; n++) {
        const f = 2 / sq[n];
        re[n] = f * (x * re[n - 1] - p * im[n - 1]);
        im[n] = f * (x * im[n - 1] + p * re[n - 1]);
        w += 2 * rho[n] * re[n];
      }
      for (let m = 1; m < N; m++) {
        let tr = re[m], ti = im[m];
        // W_mm = (2 A* W_{m-1,m} - sqrt(m) W_{m-1,m-1}) / sqrt(m)
        re[m] = (2 * (x * tr + p * ti) - sq[m] * re[m - 1]) / sq[m];
        im[m] = (2 * (x * ti - p * tr) - sq[m] * im[m - 1]) / sq[m];
        w += rho[m * N + m] * re[m];
        for (let n = m + 1; n < N; n++) {
          const nr = (2 * (x * re[n - 1] - p * im[n - 1]) - sq[m] * tr) / sq[n];
          const ni = (2 * (x * im[n - 1] + p * re[n - 1]) - sq[m] * ti) / sq[n];
          tr = re[n]; ti = im[n];
          re[n] = nr; im[n] = ni;
          w += 2 * rho[m * N + n] * nr;
        }
      }
      out[row * nx + col] = w;
      out[(np - 1 - row) * nx + col] = w; // real density matrices are mirror-symmetric in p
    }
  }
  return out;
}

/** Lifetime in us at any cat size, read between computed points on a log scale. */
export function lifetime(points, alpha) {
  const last = points.length - 1;
  if (alpha <= points[0][0]) return points[0][1];
  if (alpha >= points[last][0]) return points[last][1];
  const i = points.findIndex(([a]) => a >= alpha), [a0, t0] = points[i - 1], [a1, t1] = points[i];
  return Math.exp(Math.log(t0) + (Math.log(t1) - Math.log(t0)) * (alpha - a0) / (a1 - a0));
}
