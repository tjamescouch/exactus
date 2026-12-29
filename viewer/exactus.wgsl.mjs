// Generated from sel/exactus.sel by src/live.py through sel2metal. Do not edit: edit the .sel and run it again.
export default /* wgsl */ `
fn walsh(x0: f32, x1: f32, x2: f32, x3: f32, x4: f32, x5: f32, s0: f32, s1: f32, s2: f32, s3: f32, s4: f32, s5: f32) -> f32 {
  let t0 = x0 - 1.0;
  let t1 = s0 * t0;
  let t2 = 1.0 + t1;
  let t3 = x1 - 1.0;
  let t4 = s1 * t3;
  let t5 = 1.0 + t4;
  let t6 = t2 * t5;
  let t7 = x2 - 1.0;
  let t8 = s2 * t7;
  let t9 = 1.0 + t8;
  let t10 = t6 * t9;
  let t11 = x3 - 1.0;
  let t12 = s3 * t11;
  let t13 = 1.0 + t12;
  let t14 = t10 * t13;
  let t15 = x4 - 1.0;
  let t16 = s4 * t15;
  let t17 = 1.0 + t16;
  let t18 = t14 * t17;
  let t19 = x5 - 1.0;
  let t20 = s5 * t19;
  let t21 = 1.0 + t20;
  let t22 = t18 * t21;
  return t22;
}

fn term(w: f32, phi: f32) -> f32 {
  let t0 = w * phi;
  return t0;
}

fn row_loss(p: f32, y: f32) -> f32 {
  let t0 = p - y;
  let t1 = t0 * t0;
  return t1;
}

fn row_grad(p: f32, y: f32, w: f32, phi: f32) -> f32 {
  let t0 = p - y;
  let t1 = t0 + t0;
  let t2 = t1 * phi;
  return t2;
}

fn batch_grad(total: f32, rows: f32, w: f32, lam: f32) -> f32 {
  let t0 = total / rows;
  let t1 = 0.5 * lam;
  let t2 = w + w;
  let t3 = t1 * t2;
  let t4 = t0 + t3;
  return t4;
}

fn descend(w: f32, g: f32, norm: f32, gmax: f32, lr: f32) -> f32 {
  let t0 = f32(gmax <= 0.0);
  let t1 = f32(0.0 < gmax);
  let t2 = max(norm, 1e-30);
  let t3 = gmax / t2;
  let t4 = min(1.0, t3);
  let t5 = t1 * t4;
  let t6 = t0 + t5;
  let t7 = g * t6;
  let t8 = lr * t7;
  let t9 = w - t8;
  return t9;
}

fn shrink(w: f32, tau: f32) -> f32 {
  let t0 = sign(w);
  let t1 = abs(w);
  let t2 = t1 - tau;
  let t3 = max(t2, 0.0);
  let t4 = t0 * t3;
  return t4;
}

// One workgroup fits one output. Its 64 invocations take a row each, then a monomial each.
struct Plan { outputs: u32, monomials: u32, first: u32, last: u32, epochs: u32, batch: u32, lam: f32, gmax: f32, tau: f32, rows: u32 };
struct Output { rows: u32, lr: f32 };
@group(0) @binding(0) var<uniform> plan: Plan;
@group(0) @binding(1) var<storage, read> outputs: array<Output>;
@group(0) @binding(2) var<storage, read> masks: array<u32>;
@group(0) @binding(3) var<storage, read> rows: array<u32>;         // 64 an output: the inputs of its labelled rows
@group(0) @binding(4) var<storage, read> target_: array<f32>;      // 64 an output: what those rows should be
@group(0) @binding(5) var<storage, read_write> weights: array<f32>;  // 64 an output
@group(0) @binding(6) var<storage, read_write> logits: array<f32>;   // 64 an output: the polynomial at rows 0, 1, 2, ...

fn pm(r: u32, j: u32) -> f32 { return select(-1.0, 1.0, ((r >> j) & 1u) == 1u); }
fn bit(m: u32, j: u32) -> f32 { return f32((m >> j) & 1u); }
fn phi(r: u32, m: u32) -> f32 {
  return walsh(pm(r, 0u), pm(r, 1u), pm(r, 2u), pm(r, 3u), pm(r, 4u), pm(r, 5u), bit(m, 0u), bit(m, 1u), bit(m, 2u), bit(m, 3u), bit(m, 4u), bit(m, 5u));
}

var<workgroup> w: array<f32, 64>;
var<workgroup> p: array<f32, 64>;
var<workgroup> g: array<f32, 64>;
var<workgroup> norm: f32;

// plan.epochs passes of gradient descent on monomials first..last, plan.batch rows at a time (0 is all at once).
@compute @workgroup_size(64) fn exactusFitStep(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
  let at = group.x * 64u; let N = outputs[group.x].rows; let lr = outputs[group.x].lr;
  let B = select(plan.batch, max(N, 1u), plan.batch == 0u); let mine = i >= plan.first && i < plan.last;
  w[i] = weights[at + i];
  workgroupBarrier();
  for (var epoch = 0u; epoch < plan.epochs; epoch++) {
    for (var start = 0u; start < N; start += B) {
      let end = min(start + B, N);
      if (start + i < end) {
        var sum = 0.0; let r = rows[at + start + i];
        for (var k = plan.first; k < plan.last; k++) { sum += term(w[k], phi(r, masks[k])); }
        p[i] = sum;
      }
      workgroupBarrier();
      if (mine) {
        var total = 0.0;
        for (var r = start; r < end; r++) { total += row_grad(p[r - start], target_[at + r], w[i], phi(rows[at + r], masks[i])); }
        g[i] = batch_grad(total, f32(end - start), w[i], plan.lam);
      }
      workgroupBarrier();
      if (i == 0u) {
        var square = 0.0;
        for (var k = plan.first; k < plan.last; k++) { square += g[k] * g[k]; }
        norm = sqrt(square);
      }
      workgroupBarrier();
      if (mine) { w[i] = descend(w[i], g[i], norm, plan.gmax, lr); }
      workgroupBarrier();
    }
  }
  if (mine) { weights[at + i] = shrink(w[i], plan.tau); }
}

@compute @workgroup_size(64) fn exactusPredict(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) i: u32) {
  if (i >= plan.rows) { return; }
  var sum = 0.0;
  for (var k = 0u; k < plan.monomials; k++) { sum += term(weights[group.x * 64u + k], phi(i, masks[k])); }
  logits[group.x * 64u + i] = sum;
}
`;
