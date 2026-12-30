// From a truth table to gates: minimal DNF (Quine-McCluskey, exact cover), ANF (Moebius transform over GF(2)), and the
// checks that hold them to the table. A row is an integer whose bit j is input j. A product term is {care, value}:
// input j is in it when bit j of care is set, and bit j of value says which way.

export const popcount = x => { let n = 0; for (; x; x &= x - 1) n++; return n; };
export const holds = (term, row) => (row & term.care) === term.value;
export const evalDnf = (terms, row) => +terms.some(t => holds(t, row));
export const evalAnf = (masks, row) => masks.reduce((a, m) => a ^ +((row & m) === m), 0);

// The largest products that are true on no row outside on and dc, and on at least one row of on.
export function primeImplicants(n, on, dc = []) {
  const full = 2 ** n - 1, primes = [];
  let level = new Map([...on, ...dc].map(r => [`${full},${r}`, {care: full, value: r}]));
  while (level.size) {
    const next = new Map(), merged = new Set();
    for (const [key, {care, value}] of level) for (let bit = 1; bit <= full; bit <<= 1) {
      const other = `${care},${value ^ bit}`;
      if (!(care & bit) || !level.has(other)) continue;
      merged.add(key).add(other);
      next.set(`${care ^ bit},${value & ~bit}`, {care: care ^ bit, value: value & ~bit});
    }
    for (const [key, t] of level) if (!merged.has(key)) primes.push(t);
    level = next;
  }
  return primes.filter(t => on.some(r => holds(t, r))).sort((a, b) => popcount(a.care) - popcount(b.care) || b.care - a.care || b.value - a.value);
}

// The fewest primes that cover `on`, and among those the fewest literals: what Petrick's method gives, by branch and
// bound. `proven` is false if the search was cut off, and the cover is then only the best one found.
export function minimalCover(primes, on, most = 200000) {
  const cost = primes.map(t => 1000 + popcount(t.care)), covers = primes.map(t => new Set(on.filter(r => holds(t, r))));
  let best = null, bound = Infinity, nodes = 0;
  const search = (rows, cols, chosen, spent) => {
    if (++nodes > most) return;
    for (let again = true; again && rows.length;) {
      again = false;
      // A prime that covers nothing more than a cheaper one does is never needed.
      const left = new Map(cols.map(c => [c, rows.filter(r => covers[c].has(r))]));
      cols = cols.filter(c => left.get(c).length && !cols.some(d => d !== c && (cost[d] < cost[c] || (cost[d] === cost[c] && (left.get(d).length > left.get(c).length || d < c))) && left.get(c).every(r => covers[d].has(r))));
      const only = rows.map(r => cols.filter(c => covers[c].has(r))).find(cs => cs.length === 1);
      if (only) { chosen = [...chosen, only[0]]; spent += cost[only[0]]; rows = rows.filter(r => !covers[only[0]].has(r)); again = true; }
    }
    if (!rows.length) { if (spent < bound) { bound = spent; best = chosen; } return; }
    // Rows no two of which share a prime each need one of their own.
    let least = spent; const taken = new Set();
    const by = rows.map(r => cols.filter(c => covers[c].has(r))).sort((a, b) => a.length - b.length);
    for (const cs of by) if (!cs.some(c => taken.has(c))) { least += Math.min(...cs.map(c => cost[c])); cs.forEach(c => taken.add(c)); }
    if (least >= bound) return;
    let rest = cols;
    for (const c of [...by[0]].sort((a, b) => rows.filter(r => covers[b].has(r)).length - rows.filter(r => covers[a].has(r)).length || cost[a] - cost[b])) {
      search(rows.filter(r => !covers[c].has(r)), rest.filter(d => d !== c), [...chosen, c], spent + cost[c]);
      rest = rest.filter(d => d !== c);
    }
  };
  search([...on], primes.map((_, i) => i), [], 0);
  if (!best) {    // cut off before the first cover: take primes greedily
    best = []; let rows = [...on];
    while (rows.length) { const c = primes.map((_, i) => i).sort((a, b) => rows.filter(r => covers[b].has(r)).length - rows.filter(r => covers[a].has(r)).length)[0]; best.push(c); rows = rows.filter(r => !covers[c].has(r)); }
  }
  return {terms: best.sort((a, b) => a - b).map(i => primes[i]), proven: nodes <= most};
}

// Coefficients a[S] of the XOR of products that equals the table. Its own inverse.
export function anfTransform(bits) {
  const a = Uint8Array.from(bits);
  for (let step = 1; step < a.length; step <<= 1) for (let m = 0; m < a.length; m++) if (m & step) a[m] ^= a[m ^ step];
  return a;
}
export const anfTerms = bits => [...anfTransform(bits)].flatMap((c, m) => c ? [m] : []).sort((a, b) => popcount(a) - popcount(b) || b - a);

// Where to cut the polynomial into 0 and 1. Its sign, if no other cut gets more of the labelled rows right; else the
// best midpoint. Values are first rounded to 1/1024, so float32 and float64 cut alike; a value at the cut is 0.
export function cutLogits(yhat, cells) {
  const q = Array.from(yhat, v => Math.round(v * 1024)), rows = q.map((_, r) => r).filter(r => cells[r] !== '?');
  const right = t => rows.reduce((n, r) => n + +((q[r] > t) === (cells[r] === '1')), 0);
  const seen = [...new Set(rows.map(r => q[r]))].sort((a, b) => a - b);
  let cut = 0, most = right(0);
  for (const t of [...seen.slice(1).map((v, i) => (v + seen[i]) / 2), (seen[0] ?? 0) - 1, (seen.at(-1) ?? 0) + 1].sort((a, b) => Math.abs(a) - Math.abs(b))) if (right(t) > most) { cut = t; most = right(t); }
  return {cut: cut / 1024, bits: q.map(v => +(v > cut))};
}

// The ANF with the fewest terms, and among those the fewest literals, that gives `bits` at every row not in `loose`.
// With few loose rows every completion is tried. With more, the terms are first XORed together breadth first: layer w
// holds what w terms can give at the fixed rows, and two layers meet at what is wanted. `proven` is false if neither
// could finish, and `terms` is then null.
const layersOf = {rows: null, layers: null};
export function smallestAnf(n, bits, loose) {
  const N = 2 ** n, free = new Set(loose), fixed = [...Array(N).keys()].filter(r => !free.has(r));
  const every = () => {
    const ones = v => { v -= (v >>> 1) & 0x55555555; v = (v & 0x33333333) + ((v >>> 2) & 0x33333333); return Math.imul((v + (v >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24; };
    const words = f => { const w = [0, 0]; for (const m of anfTerms(f)) w[m >> 5] |= 1 << (m & 31); return w; };
    const unit = loose.map(r => words(Array.from({length: N}, (_, i) => +(i === r))));
    let [a, b] = words(Array.from(bits, (v, r) => free.has(r) ? 0 : v)), best = [a, b], count = ones(a) + ones(b);
    const literals = (x, y) => { let s = 0; for (let m = 0; m < N; m++) if (((m < 32 ? x : y) >>> (m & 31)) & 1) s += popcount(m); return s; };
    let least = literals(a, b);
    for (let k = 1; k < 2 ** loose.length; k++) {    // Gray code: one cell changes at a time
      const u = unit[31 - Math.clz32(k & -k)]; a ^= u[0]; b ^= u[1];
      const c = ones(a) + ones(b); if (c > count) continue;
      const l = literals(a, b); if (c < count || l < least) { best = [a, b]; count = c; least = l; }
    }
    return {terms: Array.from({length: N}, (_, m) => m).filter(m => (best[m >> 5] >>> (m & 31)) & 1), proven: true};
  };
  if (loose.length <= 14) return every();
  const H = 2 ** 20, half = f => { let lo = 0, hi = 0; fixed.forEach((r, i) => { if (f(r)) i < 20 ? lo |= 1 << i : hi |= 1 << (i - 20); }); return [lo, hi]; };
  const column = Array.from({length: N}, (_, m) => half(r => (m & ~r) === 0)), [wantLo, wantHi] = half(r => bits[r]);
  if (layersOf.rows !== String(fixed)) Object.assign(layersOf, {rows: String(fixed), layers: [new Map([[0, {l: 0, m: -1, from: null}]])]});    // outputs often share their open rows
  const {layers} = layersOf, chain = e => { const out = []; for (; e.from; e = e.from) out.push(e.m); return out; };
  const layer = w => {
    if (layers[w]) return layers[w];
    const next = new Map(), last = layer(w - 1);
    for (const [key, e] of last) for (let m = 0; m < N; m++) {
      const to = ((key % H) ^ column[m][0]) + ((Math.floor(key / H)) ^ column[m][1]) * H, l = e.l + popcount(m), was = next.get(to);
      if (was) { if (l < was.l) next.set(to, {l, m, from: e}); } else if (!layers.some(p => p.has(to))) next.set(to, {l, m, from: e});
    }
    return layers[w] = next;
  };
  for (let w = 0; w <= 8; w++) {
    if (w === 7 && loose.length <= 24) return every();
    const small = layer(w >> 1), large = layer(w - (w >> 1)); let best = null;
    for (const [key, e] of small) { const o = large.get(((key % H) ^ wantLo) + (Math.floor(key / H) ^ wantHi) * H); if (o && (!best || e.l + o.l < best.l)) best = {l: e.l + o.l, terms: [...chain(e), ...chain(o)]}; }
    if (best) return {terms: best.terms.sort((x, y) => x - y), proven: true};
  }
  return {terms: null, proven: false};
}

// The gates of one output. `bits` is the fit's answer at every row, `cells` what was asked for ('0', '1' or '?').
// With free set, the '?' rows may come out either way, whichever makes the logic smaller:
// the smaller ANF if that is the form asked for, else the smaller DNF.
export function extract(n, bits, cells, free, form = 'auto') {
  const rows = [...bits.keys()], loose = r => free && cells[r] === '?';
  const small = form === 'anf' && rows.some(loose) ? smallestAnf(n, bits, rows.filter(loose)) : null, settled = small?.terms && rows.map(r => evalAnf(small.terms, r));
  const on = rows.filter(r => settled ? settled[r] : bits[r] && !loose(r)), dc = settled ? [] : rows.filter(loose);
  const cover = minimalCover(primeImplicants(n, on, dc), on), dnf = cover.terms, proven = cover.proven && small?.proven !== false;
  const table = rows.map(r => evalDnf(dnf, r)), anf = anfTerms(table);
  if (rows.some(r => evalAnf(anf, r) !== table[r])) throw new Error('DNF and ANF disagree');    // cannot happen; never show gates if it does
  const known = rows.filter(r => cells[r] !== '?'), wrong = known.filter(r => table[r] !== +cells[r]);
  const size = {dnf: dnf.reduce((s, t) => s + popcount(t.care), 0) + (dnf.length > 1 ? dnf.length : 0), anf: anf.reduce((s, m) => s + (popcount(m) > 1 ? popcount(m) : 0), 0) + (anf.length > 1 ? anf.reduce((s, m) => s + (m ? 2 : 1), 0) : 0)};
  return {dnf, anf, table, wrong, known: known.length, proven, use: form === 'auto' ? (size.anf < size.dnf ? 'anf' : 'dnf') : form};
}

// The circuits whose Walsh polynomial has at most this degree and that match every 0 and 1 of `cells`: the first two
// found, or null if the search was cut off before it could tell. Exact, and apart from the fit. The degree is at most d
// when every coefficient a[S] of the polynomial in 0 and 1 with more than d inputs in S is 0; those are linear in the
// open cells, so they are eliminated (modulo a prime: that loses no circuit) and the cells left over are tried both ways.
export function circuitsOfDegree(n, degree, cells, most = 20000) {
  const P = 67108859, mod = v => ((v % P) + P) % P, inverse = v => { let r = 1, e = P - 2; for (v = mod(v); e; e = Math.floor(e / 2), v = v * v % P) if (e % 2) r = r * v % P; return r; };
  const all = [...cells].map((_, r) => r), open = all.filter(r => cells[r] === '?'), found = [];
  const rows = all.filter(S => popcount(S) > degree).map(S => {
    const sign = r => (r & S) !== r ? 0 : (popcount(S) - popcount(r)) % 2 ? -1 : 1;
    return {c: open.map(r => mod(sign(r))), b: mod(-all.reduce((s, r) => s + (cells[r] === '1' ? sign(r) : 0), 0))};
  });
  const system = [];
  for (let k = 0; k < open.length; k++) {
    const at = rows.findIndex(r => r.c[k]); if (at < 0) continue;
    const [row] = rows.splice(at, 1), by = inverse(row.c[k]);
    row.c = row.c.map(v => v * by % P); row.b = row.b * by % P; row.own = k;
    for (const o of [...rows, ...system]) { const f = o.c[k]; if (f) { o.c = o.c.map((v, i) => mod(v - f * row.c[i])); o.b = mod(o.b - f * row.b); } }
    system.push(row);
  }
  if (rows.some(r => r.b)) return [];
  const own = new Set(system.map(r => r.own)), rest = system.map(r => ({own: r.own, c: r.c, uses: r.c.flatMap((v, k) => v && k !== r.own ? [k] : [])}));
  const isDegree = f => { const a = Int32Array.from(f); for (let s = 1; s < a.length; s <<= 1) for (let m = 0; m < a.length; m++) if (m & s) a[m] -= a[m ^ s]; return a.every((v, S) => !v || popcount(S) <= degree); };
  let nodes = 0;
  // x: the open cells that others are worked out from, as far as they are set.
  const search = x => {
    if (found.length > 1 || ++nodes > most) return;
    let pick = -1, fewest = Infinity;
    for (let again = true; again;) {
      again = false; pick = -1; fewest = Infinity;
      for (const [i, r] of rest.entries()) {
        const left = r.uses.filter(k => x[k] === undefined), base = r.uses.reduce((s, k) => x[k] ? mod(s - r.c[k]) : s, system[i].b);
        if (left.length === 0) { if (base > 1) return; continue; }
        if (left.length <= 3) {    // few enough to see which values leave this cell 0 or 1
          const can = Array.from({length: 2 ** left.length}, (_, v) => v).filter(v => left.reduce((s, k, j) => (v >> j) & 1 ? mod(s - r.c[k]) : s, base) <= 1);
          if (!can.length) return;
          left.forEach((k, j) => { const v = (can[0] >> j) & 1; if (can.every(c => ((c >> j) & 1) === v)) { x[k] = v; again = true; } });
          if (again) break;
        }
        if (left.length < fewest) { fewest = left.length; pick = left[0]; }
      }
    }
    if (pick < 0) pick = open.findIndex((_, k) => !own.has(k) && x[k] === undefined);
    if (pick >= 0) { for (const v of [0, 1]) { const y = x.slice(); y[pick] = v; search(y); } return; }
    const f = Uint8Array.from(cells, v => +(v === '1'));
    open.forEach((r, k) => { if (!own.has(k)) f[r] = x[k]; });
    rest.forEach((r, i) => { f[open[r.own]] = r.uses.reduce((s, k) => x[k] ? mod(s - r.c[k]) : s, system[i].b); });
    if (isDegree(f)) found.push([...f]);
  };
  search(Array(open.length).fill(undefined));
  return found.length < 2 && nodes > most ? null : found;
}

// Inputs are written as a table shows them, the highest bit first.
const shown = n => Array.from({length: n}, (_, i) => n - 1 - i);
const literal = (names, t, not) => shown(names.length).flatMap(j => (t.care >> j) & 1 ? [((t.value >> j) & 1 ? '' : not) + names[j]] : []);
export const dnfText = (terms, names) => terms.map(t => literal(names, t, '¬').join('·') || '1').join(' ∨ ') || '0';
export const anfText = (masks, names) => masks.map(m => literal(names, {care: m, value: m}, '').join('·') || '1').join(' ⊕ ') || '0';

// Each output as gates: {invert, op: 'OR' | 'XOR', terms: [[{input, not}]]}, or {constant}. Inverters on inputs are shared.
export function netlist({n, outputs}) {
  const gates = {INV: 0, AND: 0, OR: 0, XOR: 0}, inverted = new Set();
  const outs = outputs.map(o => {
    const anf = o.use === 'anf', one = anf && o.anf[0] === 0, list = anf ? o.anf.filter(m => m).map(m => ({care: m, value: m})) : o.dnf;
    if (!list.length || list.some(t => !t.care)) return {constant: anf ? +one : +(list.length > 0)};
    const terms = list.map(t => shown(n).filter(j => (t.care >> j) & 1).map(j => ({input: j, not: !((t.value >> j) & 1)})));
    terms.flat().forEach(l => l.not && inverted.add(l.input));
    gates.AND += terms.filter(t => t.length > 1).length;
    if (terms.length > 1) gates[anf ? 'XOR' : 'OR']++;
    if (one) gates.INV++;
    return {invert: one, op: anf ? 'XOR' : 'OR', terms};
  });
  gates.INV += inverted.size;
  return {inputs: n, inverted: [...inverted].sort((a, b) => a - b), outputs: outs, gates};
}

// Eigenvalues of A^T A by Jacobi rotations, smallest first. A is an array of rows.
export function gramEigenvalues(A) {
  const M = A[0]?.length ?? 0, G = Array.from({length: M}, (_, i) => Float64Array.from({length: M}, (_, j) => A.reduce((s, r) => s + r[i] * r[j], 0)));
  for (let sweep = 0; sweep < 40; sweep++) {
    let off = 0;
    for (let i = 0; i < M; i++) for (let j = 0; j < i; j++) off += G[i][j] ** 2;
    if (off < 1e-20) break;
    for (let p = 0; p < M; p++) for (let q = p + 1; q < M; q++) {
      if (Math.abs(G[p][q]) < 1e-14) continue;
      const h = (G[q][q] - G[p][p]) / (2 * G[p][q]), t = (h < 0 ? -1 : 1) / (Math.abs(h) + Math.sqrt(h * h + 1)), c = 1 / Math.sqrt(t * t + 1), s = t * c;
      for (let k = 0; k < M; k++) { const a = G[k][p], b = G[k][q]; G[k][p] = c * a - s * b; G[k][q] = s * a + c * b; }
      for (let k = 0; k < M; k++) { const a = G[p][k], b = G[q][k]; G[p][k] = c * a - s * b; G[q][k] = s * a + c * b; }
    }
  }
  return G.map((r, i) => Math.max(0, r[i])).sort((a, b) => a - b);
}
