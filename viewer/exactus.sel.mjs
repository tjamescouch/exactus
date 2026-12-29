// Generated from sel/exactus.sel by src/live.py through sel2metal. Do not edit: edit the .sel and run it again.

export function walsh(x0, x1, x2, x3, x4, x5, s0, s1, s2, s3, s4, s5) {
  const t0 = x0 - 1.0;
  const t1 = s0 * t0;
  const t2 = 1.0 + t1;
  const t3 = x1 - 1.0;
  const t4 = s1 * t3;
  const t5 = 1.0 + t4;
  const t6 = t2 * t5;
  const t7 = x2 - 1.0;
  const t8 = s2 * t7;
  const t9 = 1.0 + t8;
  const t10 = t6 * t9;
  const t11 = x3 - 1.0;
  const t12 = s3 * t11;
  const t13 = 1.0 + t12;
  const t14 = t10 * t13;
  const t15 = x4 - 1.0;
  const t16 = s4 * t15;
  const t17 = 1.0 + t16;
  const t18 = t14 * t17;
  const t19 = x5 - 1.0;
  const t20 = s5 * t19;
  const t21 = 1.0 + t20;
  const t22 = t18 * t21;
  return t22;
}

export function term(w, phi) {
  const t0 = w * phi;
  return t0;
}

export function row_loss(p, y) {
  const t0 = p - y;
  const t1 = t0 * t0;
  return t1;
}

export function row_grad(p, y, w, phi) {
  const t0 = p - y;
  const t1 = t0 + t0;
  const t2 = t1 * phi;
  return t2;
}

export function batch_grad(total, rows, w, lam) {
  const t0 = total / rows;
  const t1 = 0.5 * lam;
  const t2 = w + w;
  const t3 = t1 * t2;
  const t4 = t0 + t3;
  return t4;
}

export function descend(w, g, norm, gmax, lr) {
  const t0 = (gmax <= 0.0 ? 1 : 0);
  const t1 = (0.0 < gmax ? 1 : 0);
  const t2 = Math.max(norm, 1e-30);
  const t3 = gmax / t2;
  const t4 = Math.min(1.0, t3);
  const t5 = t1 * t4;
  const t6 = t0 + t5;
  const t7 = g * t6;
  const t8 = lr * t7;
  const t9 = w - t8;
  return t9;
}

export function shrink(w, tau) {
  const t0 = Math.sign(w);
  const t1 = Math.abs(w);
  const t2 = t1 - tau;
  const t3 = Math.max(t2, 0.0);
  const t4 = t0 * t3;
  return t4;
}

// The monomials of `masks` at every row: phi[r][k] is walsh of row r's inputs. Bit j of a row or a mask is input j.
export function design(rows, masks) {
  const pm = (r, j) => (r >> j) & 1 ? 1 : -1, bit = (m, j) => (m >> j) & 1;
  return Array.from(rows, r => Float64Array.from(masks, m => walsh(pm(r, 0), pm(r, 1), pm(r, 2), pm(r, 3), pm(r, 4), pm(r, 5), bit(m, 0), bit(m, 1), bit(m, 2), bit(m, 3), bit(m, 4), bit(m, 5))));
}

// The polynomial at each of `rows`.
export function exactusPredict(rows, masks, w) {
  return Float64Array.from(design(rows, masks), phi => { let p = 0; for (let k = 0; k < w.length; k++) p += term(w[k], phi[k]); return p; });
}

// `epochs` passes of gradient descent on the weights of `masks`, over `rows` in their order, `batch` at a time (0 is all
// of them at once). Returns the new weights, shrunk by tau at the end.
export function exactusFitStep(rows, target, masks, w0, {epochs, batch = 0, lr, lam = 0, gmax = 0, tau = 0}) {
  const N = rows.length, M = masks.length, B = batch || N, phi = design(rows, masks), w = Float64Array.from(w0), p = new Float64Array(N), g = new Float64Array(M);
  for (let epoch = 0; epoch < epochs; epoch++) for (let from = 0; from < N; from += B) {
    const to = Math.min(from + B, N);
    for (let r = from; r < to; r++) { p[r] = 0; for (let k = 0; k < M; k++) p[r] += term(w[k], phi[r][k]); }
    let square = 0;
    for (let k = 0; k < M; k++) {
      let total = 0;
      for (let r = from; r < to; r++) total += row_grad(p[r], target[r], w[k], phi[r][k]);
      g[k] = batch_grad(total, to - from, w[k], lam); square += g[k] * g[k];
    }
    const norm = Math.sqrt(square);
    for (let k = 0; k < M; k++) w[k] = descend(w[k], g[k], norm, gmax, lr);
  }
  return w.map(v => shrink(v, tau));
}
