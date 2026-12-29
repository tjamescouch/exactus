// Generated from sel/exactus.sel by src/live.py through sel2metal. Do not edit: edit the .sel and run it again.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define DEVICE device
#else
#include <cmath>
using std::fabs; using std::fmax; using std::fmin; using std::sqrt;
#define DEVICE
#endif

inline float sel_sign(float x) { return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f; }

inline float walsh(float x0, float x1, float x2, float x3, float x4, float x5, float s0, float s1, float s2, float s3, float s4, float s5) {
  const float t0 = x0 - 1.0f;
  const float t1 = s0 * t0;
  const float t2 = 1.0f + t1;
  const float t3 = x1 - 1.0f;
  const float t4 = s1 * t3;
  const float t5 = 1.0f + t4;
  const float t6 = t2 * t5;
  const float t7 = x2 - 1.0f;
  const float t8 = s2 * t7;
  const float t9 = 1.0f + t8;
  const float t10 = t6 * t9;
  const float t11 = x3 - 1.0f;
  const float t12 = s3 * t11;
  const float t13 = 1.0f + t12;
  const float t14 = t10 * t13;
  const float t15 = x4 - 1.0f;
  const float t16 = s4 * t15;
  const float t17 = 1.0f + t16;
  const float t18 = t14 * t17;
  const float t19 = x5 - 1.0f;
  const float t20 = s5 * t19;
  const float t21 = 1.0f + t20;
  const float t22 = t18 * t21;
  return t22;
}

inline float term(float w, float phi) {
  const float t0 = w * phi;
  return t0;
}

inline float row_loss(float p, float y) {
  const float t0 = p - y;
  const float t1 = t0 * t0;
  return t1;
}

inline float row_grad(float p, float y, float, float phi) {
  const float t0 = p - y;
  const float t1 = t0 + t0;
  const float t2 = t1 * phi;
  return t2;
}

inline float batch_grad(float total, float rows, float w, float lam) {
  const float t0 = total / rows;
  const float t1 = 0.5f * lam;
  const float t2 = w + w;
  const float t3 = t1 * t2;
  const float t4 = t0 + t3;
  return t4;
}

inline float descend(float w, float g, float norm, float gmax, float lr) {
  const float t0 = (gmax <= 0.0f ? 1.0f : 0.0f);
  const float t1 = (0.0f < gmax ? 1.0f : 0.0f);
  const float t2 = fmax(norm, 1e-30f);
  const float t3 = gmax / t2;
  const float t4 = fmin(1.0f, t3);
  const float t5 = t1 * t4;
  const float t6 = t0 + t5;
  const float t7 = g * t6;
  const float t8 = lr * t7;
  const float t9 = w - t8;
  return t9;
}

inline float shrink(float w, float tau) {
  const float t0 = sel_sign(w);
  const float t1 = fabs(w);
  const float t2 = t1 - tau;
  const float t3 = fmax(t2, 0.0f);
  const float t4 = t0 * t3;
  return t4;
}

struct ExactusPlan { unsigned rows, monomials, epochs, batch; float lr, lam, gmax, tau; };

inline float exactus_phi(unsigned r, unsigned m) {
#define PM(j) ((r >> j) & 1u ? 1.0f : -1.0f)
#define BIT(j) ((m >> j) & 1u ? 1.0f : 0.0f)
  return walsh(PM(0), PM(1), PM(2), PM(3), PM(4), PM(5), BIT(0), BIT(1), BIT(2), BIT(3), BIT(4), BIT(5));
#undef PM
#undef BIT
}

// The polynomial at one row.
inline float exactus_predict(ExactusPlan plan, unsigned row, const DEVICE unsigned* masks, const DEVICE float* w) {
  float sum = 0.0f;
  for (unsigned k = 0; k < plan.monomials; k++) sum += term(w[k], exactus_phi(row, masks[k]));
  return sum;
}

// plan.epochs passes of gradient descent, plan.batch rows at a time (0 is all at once), at most 64 rows and 64 monomials.
inline void exactus_fit(ExactusPlan plan, const DEVICE unsigned* rows, const DEVICE float* target, const DEVICE unsigned* masks, DEVICE float* w) {
  float p[64], g[64];
  const unsigned B = plan.batch ? plan.batch : plan.rows;
  for (unsigned epoch = 0; epoch < plan.epochs; epoch++) for (unsigned from = 0; from < plan.rows; from += B) {
    const unsigned to = from + B < plan.rows ? from + B : plan.rows;
    for (unsigned r = from; r < to; r++) p[r - from] = exactus_predict(plan, rows[r], masks, w);
    float square = 0.0f;
    for (unsigned k = 0; k < plan.monomials; k++) {
      float total = 0.0f;
      for (unsigned r = from; r < to; r++) total += row_grad(p[r - from], target[r], w[k], exactus_phi(rows[r], masks[k]));
      g[k] = batch_grad(total, float(to - from), w[k], plan.lam);
      square += g[k] * g[k];
    }
    const float norm = sqrt(square);
    for (unsigned k = 0; k < plan.monomials; k++) w[k] = descend(w[k], g[k], norm, plan.gmax, plan.lr);
  }
  for (unsigned k = 0; k < plan.monomials; k++) w[k] = shrink(w[k], plan.tau);
}

#ifdef __METAL_VERSION__
kernel void exactusFitStep(constant ExactusPlan& plan [[buffer(0)]], const device unsigned* rows [[buffer(1)]], const device float* target [[buffer(2)]],
                           const device unsigned* masks [[buffer(3)]], device float* w [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i == 0) exactus_fit(plan, rows, target, masks, w);
}
kernel void exactusPredict(constant ExactusPlan& plan [[buffer(0)]], const device unsigned* rows [[buffer(1)]], device float* out [[buffer(2)]],
                           const device unsigned* masks [[buffer(3)]], const device float* w [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  out[i] = exactus_predict(plan, rows[i], masks, w);
}
#endif
