"""Lower sel/exactus.sel through sel2metal, and wrap the laws in the loops of a solver.

    SEL2METAL=/path/to/sel2metal python src/live.py

Writes the committed kernels, so running or testing the workbench needs no compiler:
  viewer/exactus.wgsl.mjs   float32 WGSL, compute entry points exactusFitStep and exactusPredict
  viewer/exactus.sel.mjs    float64 JavaScript, functions of the same names: the reference and the fallback
  kernels/exactus.metal     float32 Metal, the same two kernels; the file is also valid C++17

The laws (the monomials, the loss, its gradient, the update) come from the .sel file and from the compiler's own
derivatives. The loops below only add terms up and count epochs.
"""
from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
LAWS = {
    "walsh": "x0 x1 x2 x3 x4 x5 s0 s1 s2 s3 s4 s5", "term": "w phi", "row_loss": "p y", "row_grad": "p y w phi",
    "batch_grad": "total rows w lam", "descend": "w g norm gmax lr", "shrink": "w tau",
}


def find_sel2metal() -> str:
    named = [os.environ.get("SEL2METAL"), shutil.which("sel2metal"), str(pathlib.Path.home() / "dev/sel2metal/build/sel2metal")]
    for path in named:
        if path and pathlib.Path(path).exists():
            return path
    raise SystemExit("Set SEL2METAL=/path/to/sel2metal.")


def constant(text: str) -> float:
    """`sel2metal ir` prints six significant digits, so a constant that uses all six may have lost some."""
    if len(re.sub(r"e.*|[-.]", "", text).strip("0")) >= 6:
        raise SystemExit(f"constant {text} may be rounded: write it in sel/exactus.sel as a ratio of short numbers")
    return float(text)


def read_ir(text: str, params: list[str]):
    """The forward graph as (register, op, arguments), with the slices of the input read as parameter names."""
    body, names, lines = [], {}, iter(text.splitlines())
    for s in lines:
        if s.startswith("; target ") and "(forward)" in s:
            break
    for s in map(str.strip, lines):
        if s.startswith("outputs:"):
            out = re.search(r"%(\d+)", s)[1]
            return body, names.get(out, "%" + out)
        m = re.match(r"%(\d+)\s*:\s*[^=]+=\s*(\w+)(.*)$", s)
        if not m:
            continue
        reg, op, rest = m.groups()
        args = re.findall(r"%(\d+)", rest)
        if op == "Input":
            names[reg] = "*"
        elif op == "Slice":
            names[reg] = params[int(re.search(r"axis=0,\s*(\d+)\.\.", rest)[1])]
        elif op in ("Reshape", "Broadcast"):
            names[reg] = params[0] if names.get(args[0]) == "*" else names.get(args[0], "%" + args[0])
        elif op == "Const":
            body.append(("%" + reg, op, [constant(re.search(r"\[([^\]]+)\]", rest)[1].strip())]))
        else:
            body.append(("%" + reg, op, [names.get(a, "%" + a) for a in args]))
    raise SystemExit("no forward graph in the IR:\n" + text[:800])


CMP = {"CmpLt": "<", "CmpLe": "<=", "CmpGt": ">", "CmpGe": ">="}
WGSL = {"Add": "{0} + {1}", "Sub": "{0} - {1}", "Mul": "{0} * {1}", "Div": "{0} / {1}", "Neg": "-{0}", "Abs": "abs({0})", "Sign": "sign({0})",
        "MinElem": "min({0}, {1})", "MaxElem": "max({0}, {1})", **{k: f"f32({{0}} {v} {{1}})" for k, v in CMP.items()}}
JS = {**WGSL, "Abs": "Math.abs({0})", "Sign": "Math.sign({0})", "MinElem": "Math.min({0}, {1})", "MaxElem": "Math.max({0}, {1})",
      **{k: f"({{0}} {v} {{1}} ? 1 : 0)" for k, v in CMP.items()}}
MSL = {**WGSL, "Abs": "fabs({0})", "Sign": "sel_sign({0})", "MinElem": "fmin({0}, {1})", "MaxElem": "fmax({0}, {1})",
       **{k: f"({{0}} {v} {{1}} ? 1.0f : 0.0f)" for k, v in CMP.items()}}


def emit(name: str, params: list[str], body, out: str, style: str) -> str:
    table, suffix = {"js": (JS, ""), "wgsl": (WGSL, ""), "metal": (MSL, "f")}[style]
    const = {d: a[0] for d, op, a in body if op == "Const"}
    new = {d: f"t{i}" for i, d in enumerate(d for d, op, _ in body if op != "Const")}

    def ref(a: str) -> str:
        if a not in const:
            return new.get(a, a)
        s = repr(const[a])
        return (f"({s})" if const[a] < 0 else s) + suffix

    def used(p: str) -> bool:
        return p == out or any(p in a for _, op, a in body if op != "Const")

    rows = [(new[d], table[op].format(*map(ref, a))) for d, op, a in body if op != "Const"]
    head, let = {
        "js": (f"export function {name}({', '.join(params)}) {{", "const"),
        "wgsl": (f"fn {name}({', '.join(p + ': f32' for p in params)}) -> f32 {{", "let"),
        "metal": (f"inline float {name}({', '.join('float ' + p if used(p) else 'float' for p in params)}) {{", "const float"),
    }[style]
    return "\n".join([head, *(f"  {let} {d} = {e};" for d, e in rows), f"  return {ref(out)};", "}"])


JS_LOOPS = """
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
"""

WGSL_LOOPS = """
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
"""

METAL_HEAD = """#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define DEVICE device
#else
#include <cmath>
using std::fabs; using std::fmax; using std::fmin; using std::sqrt;
#define DEVICE
#endif

inline float sel_sign(float x) { return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f; }
"""

METAL_LOOPS = """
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
"""


def generate() -> dict[str, str]:
    s2m, sel = find_sel2metal(), (ROOT / "sel" / "exactus.sel").read_text()
    made = {"js": [], "wgsl": [], "metal": []}
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        for name, params in ((n, p.split()) for n, p in LAWS.items()):
            np.savez(tmp / "p.npz", p_in=np.linspace(0.31, 0.83, len(params)))
            (tmp / "p.sel").write_text(f"{sel}\nprobe_out = {name}({', '.join(f'p_in[{i}]' for i in range(len(params)))})\n")
            got = subprocess.run([s2m, "ir", str(tmp / "p.sel"), "probe_out", "--data", str(tmp / "p.npz")], text=True, capture_output=True)
            if got.returncode:
                raise SystemExit(f"{name}: {got.stderr or got.stdout}")
            body, out = read_ir(got.stdout, params)
            for style, parts in made.items():
                parts.append(emit(name, params, body, out, style))
            print(f"  {name:12s}{sum(op != 'Const' for _, op, _ in body):3d} operations")
    note = "// Generated from sel/exactus.sel by src/live.py through sel2metal. Do not edit: edit the .sel and run it again.\n"
    return {
        "viewer/exactus.sel.mjs": note + "\n" + "\n\n".join(made["js"]) + "\n" + JS_LOOPS,
        "viewer/exactus.wgsl.mjs": note + "export default /* wgsl */ `\n" + "\n\n".join(made["wgsl"]) + "\n" + WGSL_LOOPS + "`;\n",
        "kernels/exactus.metal": note + METAL_HEAD + "\n" + "\n\n".join(made["metal"]) + "\n" + METAL_LOOPS,
    }


def main() -> None:
    for path, text in generate().items():
        (ROOT / path).write_text(text)


if __name__ == "__main__":
    main()
