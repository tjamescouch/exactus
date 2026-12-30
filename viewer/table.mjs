// Truth tables: the presets, hiding and flipping cells, reading pasted text, and the link that holds one.
// A table is {name, inputs, outputs, cells}: names with number 0 first, and a string of 2^n characters 0, 1 or ? per
// output. Character r is the output when input j is bit j of r.
import {compressToEncodedURIComponent, decompressFromEncodedURIComponent} from './vendor/lz-string.mjs';
import {LIMITS} from './solver.mjs';
import {nameProblem} from './verilog.mjs';

const of = (name, inputs, outputs, f, more) => {
  const ins = inputs.split(' ').reverse(), outs = outputs.split(' ');    // inputs are written as they are shown, highest bit first
  const rows = Array.from({length: 2 ** ins.length}, (_, r) => [f(Object.fromEntries(ins.map((n, j) => [n, (r >> j) & 1])), r)].flat());
  return {name, inputs: ins, outputs: outs, cells: outs.map((_, i) => rows.map(v => v[i] === undefined ? '?' : String(+v[i])).join('')), ...more};
};
const SEGMENTS = ['1111110', '0110000', '1101101', '1111001', '0110011', '1011011', '1011111', '1110000', '1111111', '1111011'];    // a..g of the digits 0 to 9, as in seven_segment_recovery.py
const sum = (v, bits) => Array.from({length: bits}, (_, i) => (v >> i) & 1);
export const PRESETS = {
  Gates: [
    of('and2', 'a b', 'y', v => v.a & v.b), of('or2', 'a b', 'y', v => v.a | v.b), of('nand2', 'a b', 'y', v => 1 - (v.a & v.b)), of('nor2', 'a b', 'y', v => 1 - (v.a | v.b)),
    of('xor2', 'a b', 'y', v => v.a ^ v.b), of('xnor2', 'a b', 'y', v => 1 - (v.a ^ v.b)), of('maj3', 'a b c', 'y', v => v.a + v.b + v.c > 1), of('mux3', 's a b', 'y', v => v.s ? v.b : v.a), of('par3', 'a b c', 'y', v => v.a ^ v.b ^ v.c)],
  Arithmetic: [
    of('ha', 'a b', 'sum carry', v => sum(v.a + v.b, 2)), of('fa', 'a b cin', 'sum cout', v => sum(v.a + v.b + v.cin, 2)),
    of('ra2', 'a1 a0 b1 b0', 's0 s1 cout', v => sum(2 * v.a1 + v.a0 + 2 * v.b1 + v.b0, 3)),
    of('alu2', 'op1 op0 a1 a0 b1 b0', 'y0 y1 carry', v => { const a = 2 * v.a1 + v.a0, b = 2 * v.b1 + v.b0; return sum([a + b, a & b, a | b, a ^ b][2 * v.op1 + v.op0], 3); })],
  Decoders: [of('bcd7seg', 'b3 b2 b1 b0', 'a b c d e f g', (v, r) => r > 9 ? [] : [...SEGMENTS[r]].map(Number), {free: true})],
};
export const preset = name => Object.values(PRESETS).flat().find(p => p.name === String(name).toLowerCase());

// Hides all but a share p of the specified rows, then flips each cell that is left with probability eps. The same seed
// gives the same choice, and a larger p or eps keeps what a smaller one chose.
export function corrupt(cells, {p = 1, eps = 0, seed = 1}) {
  let s = seed >>> 0;
  const random = () => { s = (s + 0x6D2B79F5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const rank = Array.from(cells[0], random), flips = cells.map(c => Array.from(c, random));
  const rows = rank.map((_, r) => r).filter(r => cells.some(c => c[r] !== '?')).sort((a, b) => rank[a] - rank[b]);
  const seen = new Set(rows.slice(0, Math.max(1, Math.round(p * rows.length))));
  return cells.map((c, i) => Array.from(c, (v, r) => v === '?' || !seen.has(r) ? '?' : flips[i][r] < eps ? String(1 - v) : v).join(''));
}

// Reads a pasted table: CSV, tabs, spaces, Markdown, or bare digits like "01 1". Inputs come first, highest bit first;
// rows that are missing are '?'. The inputs end at '|', '->', ':' or '=' if every row has one there; else at the
// current number of inputs if that fits, or at the fewest columns that tell every row apart, and
// then `note` says so.
export function readTable(text, now = {}) {
  const fail = m => { throw new Error(m); };
  let lines = text.split(/\r?\n/).map(l => l.trim()).filter(l => l && !/^[\s|:+=-]+$/.test(l)), split = null, names = null;
  if (!lines.length) fail('there is no table in that text');
  const markdown = lines.every(l => l.startsWith('|'));
  if (!markdown && lines.every(l => /->|=>|[|:=]/.test(l))) split = lines.map(l => l.split(/->|=>|[|:=]/).map(s => s.trim()));
  if (split?.some(s => s.length !== 2)) fail('each row needs one mark between its inputs and its outputs');
  const parts = s => { const t = s.replace(/^\||\|$/g, '').split(/[\s,;|]+/).map(v => v.trim().replace(/^["'`]|["'`]$/g, '')).filter(Boolean); return t.every(v => /^[01?xX*-]+$/.test(v)) ? t.flatMap(v => [...v]) : t; };
  let rows = split ? split.map(s => { const [a, b] = s.map(parts); return {cells: [...a, ...b], at: a.length}; }) : lines.map(l => ({cells: parts(l)}));
  const value = v => v === '0' || v === '1' ? v : /^[?xX*-]$/.test(v) ? '?' : null;
  const heading = rows[0].cells.some(v => value(v) === null);
  if (heading) names = rows.shift().cells;
  if (!rows.length) fail('there are names but no rows');
  if (!heading && rows.length === 1 && [2, 4, 8, 16, 32, 64].includes(rows[0].cells.length)) rows = rows[0].cells.map(v => ({cells: [v]}));    // one string: the output of rows 0, 1, 2, ...
  const wide = rows[0].cells.length, bad = rows.findIndex(r => r.cells.length !== wide || r.cells.some(v => value(v) === null));
  if (bad >= 0) fail(`row ${bad + 1} of the table does not have ${wide} cells of 0, 1 or ?`);
  if (names && names.length !== wide) fail(`the heading has ${names.length} names but the rows have ${wide} cells`);
  const cells = rows.map(r => r.cells.map(value)), distinct = n => cells.every(r => !r.slice(0, n).includes('?')) && new Set(cells.map(r => r.slice(0, n).join(''))).size === cells.length;
  let n = rows[0].at;
  if (n === undefined && now.n + now.m === wide && distinct(now.n)) n = now.n;
  const guessed = n === undefined;
  if (guessed) n = Array.from({length: wide - 1}, (_, i) => i + 1).find(k => 2 ** k >= cells.length && distinct(k));
  let index = r => parseInt(cells[r].slice(0, n).join(''), 2), outs = n;
  const twice = now.n + now.m === wide && cells.every(r => !r.slice(0, now.n).includes('?'));    // at the grid's widths, and no other width tells the rows apart
  if (n === undefined && !twice && Number.isInteger(Math.log2(cells.length)) && cells.length > 1) { n = Math.log2(cells.length); index = r => r; outs = 0; }    // outputs alone
  if (!n) fail('two rows have the same inputs, or the inputs are not all 0 or 1');
  if (outs && !distinct(n)) fail('two rows have the same inputs, or the inputs are not all 0 or 1');
  const m = wide - outs;
  if (n > LIMITS.inputs || m > LIMITS.outputs || m < 1) fail(`that is ${n} inputs and ${m} outputs; exactus takes 1 to ${LIMITS.inputs} and 1 to ${LIMITS.outputs}`);
  const table = Array.from({length: m}, () => Array(2 ** n).fill('?'));
  cells.forEach((r, k) => r.slice(outs).forEach((v, i) => { table[i][index(k)] = v; }));
  const plain = {inputs: Array.from({length: n}, (_, i) => `x${i}`), outputs: Array.from({length: m}, (_, i) => `y${i}`)};
  const own = names && {inputs: outs ? names.slice(0, n).reverse() : plain.inputs, outputs: names.slice(outs)};
  const problem = own && nameProblem({name: 'circuit', ...own});
  return {name: 'circuit', ...(own && !problem ? own : plain), cells: table.map(c => c.join('')), note: (guessed ? outs ? `The table was read as ${n} inputs and ${m} outputs; if that is wrong, put | before the outputs. ` : 'The table was read as outputs only, for rows 0, 1, 2 and so on. ' : '') + (problem ? `Its names were replaced: ${problem}. ` : '')};
}

export const writeTable = ({inputs, outputs, cells}) => [[...inputs].reverse().concat(outputs).join(','), ...Array.from(cells[0], (_, r) => [...r.toString(2).padStart(inputs.length, '0'), ...cells.map(c => c[r])].join(','))].join('\n') + '\n';

// #tt=fa opens a preset; anything else is the table and the settings, as compressed JSON.
export const writeHash = state => '#tt=' + compressToEncodedURIComponent(JSON.stringify(state));
export function readHash(hash) {
  const m = hash.match(/^#tt=(.+)$/); if (!m) return null;
  if (preset(m[1])) return {...preset(m[1])};
  let s; try { s = JSON.parse(decompressFromEncodedURIComponent(m[1])); } catch { /* s stays undefined */ }
  const list = (v, most) => Array.isArray(v) && v.length >= 1 && v.length <= most && v.every(x => typeof x === 'string');
  const table = v => list(v, LIMITS.outputs) && v.length === s.outputs.length && v.every(c => c.length === 2 ** s.inputs.length && /^[01?]+$/.test(c));
  const number = (v, lo, hi) => v === undefined || (typeof v === 'number' && v >= lo && v <= hi);
  if (!s || typeof s.name !== 'string' || !list(s.inputs, LIMITS.inputs) || !list(s.outputs, LIMITS.outputs) || nameProblem(s) || !table(s.cells) || (s.truth !== undefined && !table(s.truth))
    || !number(s.degree, 0, LIMITS.inputs) || !number(s.p, 0, 1) || !number(s.eps, 0, 1) || !number(s.seed, 0, 2 ** 32)) throw new Error('this link does not hold a table exactus can read');
  return {name: s.name, inputs: s.inputs, outputs: s.outputs, cells: s.cells, truth: s.truth, degree: s.degree, p: s.p, eps: s.eps, seed: s.seed, free: !!s.free, form: ['dnf', 'anf'].includes(s.form) ? s.form : 'auto'};
}

export const openIn = {
  owaveform: (...sources) => 'https://tjamescouch.github.io/owaveform/#src=' + compressToEncodedURIComponent(sources.join('\n')),
};
