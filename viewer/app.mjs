// The workbench: the grid on the left is the only state that matters; everything on the right is computed from it.
import {anfText, dnfText} from './logic.mjs';
import {CUT_SHORT, LIMITS, cpuBackend, fit, makePlan, sameAnswers, solve, verdict as judge} from './solver.mjs';
import {PRESETS, corrupt, openIn, preset, readHash, readTable, writeHash, writeTable} from './table.mjs';
import {emitVerilogModule, emitVerilogTestbench, nameProblem} from './verilog.mjs';
import {Scope, monomialName} from './scope.mjs';
import {drawSchematic} from './schematic.mjs';
import {openGpu} from './gpu.mjs';

const $ = id => document.getElementById(id), scope = new Scope($('scope'));
const el = (tag, props = {}, ...kids) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(props)) k in e && k !== 'role' ? e[k] = v : e.setAttribute(k, v); e.append(...kids); return e; };
const options = (select, list, value) => { select.replaceChildren(...list.map(([v, text]) => el('option', {value: v}, text))); select.value = value; };
const upto = (lo, hi) => Array.from({length: hi - lo + 1}, (_, i) => [lo + i, String(lo + i)]);

// S.cells is what the grid shows and the fit sees. S.truth is the table before rows were hidden and bits flipped.
let S, gpu = null, backend = cpuBackend, why = '', turn = 0, result = null, at = {row: 0, bit: 0}, tab = 'logic';
const n = () => S.inputs.length, m = () => S.outputs.length, whole = () => S.p === 1 && S.eps === 0;

function load(table) {
  S = {degree: undefined, p: 1, eps: 0, seed: 1, free: false, form: 'auto', ...Object.fromEntries(Object.entries(table).filter(([, v]) => v !== undefined))};
  S.truth ??= S.cells; at = {row: 0, bit: 0};
  shape(); change();
}

// Everything the size and the names decide.
function shape() {
  options($('n'), upto(1, LIMITS.inputs), n()); options($('m'), upto(1, LIMITS.outputs), m()); options($('bit'), S.outputs.map((o, i) => [i, o]), at.bit);
  options($('degree'), [['', `${n()} (all)`], ...upto(0, n() - 1).reverse()], S.degree === undefined || S.degree >= n() ? '' : S.degree);
  const order = Array.from({length: n()}, (_, i) => n() - 1 - i), th = (text, cls, more) => el('th', {className: cls, scope: 'col', role: 'columnheader', ...more}, text);
  $('grid').replaceChildren(
    el('thead', {role: 'rowgroup'}, el('tr', {role: 'row'}, th('#', 'n'), ...order.map(j => th(S.inputs[j], 'in')), ...S.outputs.map((o, i) => th(o, i ? '' : 'first')), th('', 'mark', {'aria-label': 'Match'}))),
    el('tbody', {role: 'rowgroup'}, ...Array.from({length: 2 ** n()}, (_, r) => el('tr', {role: 'row'},
      el('th', {className: 'n', scope: 'row', role: 'rowheader'}, String(r)), ...order.map(j => el('td', {role: 'gridcell', style: 'color:#b4b4bb'}, String((r >> j) & 1))),
      ...S.outputs.map((_, i) => el('td', {className: i ? 'cell' : 'cell first', role: 'gridcell', 'data-row': r, 'data-bit': i, tabIndex: r === at.row && i === at.bit ? 0 : -1})), el('td', {className: 'mark', role: 'gridcell'})))));
}
const cellAt = (row, bit) => $('grid').querySelector(`[data-row="${row}"][data-bit="${bit}"]`);

function paintGrid() {
  const fresh = result && !result.stale;
  for (const row of $('grid').tBodies[0].rows) {
    const r = row.rowIndex - 1; let wrong = 0, known = 0;
    row.className = r === at.row ? 'now' : '';
    for (const c of row.querySelectorAll('.cell')) {
      const i = +c.dataset.bit, v = S.cells[i][r], got = fresh ? result.outputs[i].table[r] : null, bad = got !== null && v !== '?' && +v !== got;
      known += v !== '?'; wrong += bad;
      c.dataset.value = v; c.classList.toggle('bad', bad); c.replaceChildren(el('span', {}, v, ...(v === '?' && got !== null ? [el('small', {}, String(got))] : [])));
      c.setAttribute('aria-label', `${S.outputs[i]}, row ${r}: ${v === '?' ? 'not specified' : v}${got === null ? '' : bad ? `, but the logic gives ${got}` : v === '?' ? `, the logic gives ${got}` : ', matches'}`);
    }
    const mark = row.lastChild; mark.className = wrong ? 'mark bad' : 'mark'; mark.textContent = !fresh ? '' : wrong ? `✗ ${wrong} wrong` : known ? '✓' : 'open';
  }
}

function saveHash() {
  const p = preset(S.name), same = p && whole() && S.degree === undefined && S.form === 'auto' && !!p.free === S.free && String([p.inputs, p.outputs, p.cells]) === String([S.inputs, S.outputs, S.cells]);
  const {name, inputs, outputs, cells, truth, degree, p: kept, eps, seed, free, form} = S;
  const hash = same ? '#tt=' + S.name : writeHash({name, inputs, outputs, cells, ...(whole() ? {} : {truth, p: kept, eps, seed}), degree, free, form});
  history.replaceState(null, '', hash); $('preset').value = same ? S.name : '';
}

// The table or a setting changed: what is on the right belongs to the old one until the new fit is done.
function change() {
  $('free').value = +S.free; $('form').value = S.form; $('p').value = S.p * 100; $('eps').value = S.eps * 100; $('seed').value = S.seed;
  $('pOut').textContent = `${Math.round(S.p * 100)}%`; $('epsOut').textContent = `${Math.round(S.eps * 100)}%`;
  if (result) result.stale = true;
  saveHash(); paintGrid(); run();
}

const frame = () => new Promise(f => { const t = setTimeout(f, 60); requestAnimationFrame(() => { clearTimeout(t); f(); }); });    // a hidden tab gets no animation frames
const stale = on => { for (const id of ['view-logic', 'view-schematic', 'view-verilog', 'view-testbench', 'truth', 'why']) $(id).classList.toggle('stale', on); for (const b of document.querySelectorAll('.act')) b.tagName === 'A' ? on ? (b.setAttribute('aria-disabled', 'true'), b.removeAttribute('href')) : b.removeAttribute('aria-disabled') : b.disabled = on; };

// One worker at a time; a newer table stops the search for an older one.
let worker = null, searching = null;
const halt = () => { if (searching) { worker.terminate(); worker = searching = null; } };
const gates = (plan, {yhat}, settings) => new Promise((done, failed) => {
  halt(); worker ??= new Worker(new URL('worker.mjs', import.meta.url), {type: 'module'}); searching = done;
  worker.onmessage = e => { searching = null; done(e.data); };
  worker.onerror = e => { e.preventDefault(); halt(); failed(new Error(e.message || 'the worker did not start')); };
  worker.postMessage({plan, fit: {yhat}, settings});
});

async function run() {
  halt();
  const mine = ++turn, plan = makePlan({n: n(), m: m(), cells: S.cells, degree: S.degree});
  verdict('FITTING', 'busy'); stale(true); scope.begin(plan.masks, S.inputs); $('diff').textContent = '–';
  let last;
  try {
    for await (last of fit(plan, backend)) {
      if (mine !== turn) return;
      meters(plan, last); scope.push(last.w[at.bit]);
      await frame();
      if (mine !== turn) return;
    }
  } catch (e) {
    if (mine !== turn) return;
    if (backend === cpuBackend) { verdict('ERROR', 'wrong'); $('why').textContent = e.message; throw e; }
    gpu = null; backend = cpuBackend; why = `WebGPU stopped (${e.message}), so this ran in JavaScript. `; backends();
    return run();
  }
  let note = '', ref = last;
  const settings = {free: S.free, form: S.form};
  try {
    if (backend !== cpuBackend) {    // the same fit on the reference: the tables have to be the same
      ref = await solve(plan); if (mine !== turn) return;
      $('diff').textContent = Math.max(...ref.w.flatMap((w, i) => Array.from(w, (v, k) => Math.abs(v - last.w[i][k])))).toExponential(1);
    }
    let found = await gates(plan, last, settings); if (mine !== turn) return;
    if (ref !== last && !sameAnswers(plan, last, ref)) {
      const other = await gates(plan, ref, settings); if (mine !== turn) return;
      if (String(other.outputs.map(o => o.table)) !== String(found.outputs.map(o => o.table))) { found = other; last = ref; note = 'WebGPU and JavaScript disagreed on a cell; this is the JavaScript result. '; }
    }
    result = {plan, last, ...found};
  } catch (e) { if (mine !== turn) return; verdict('ERROR', 'wrong'); $('why').textContent = e.message; throw e; }
  show(note);
}

function meters(plan, s) {
  const o = plan.outputs[at.bit], e = s.mse[at.bit];
  $('epoch').textContent = `${s.epoch}/${s.epochs} ${s.done ? '' : s.stage}`; $('mse').textContent = o.rows.length ? e.toExponential(1) : '–';
  $('sigma').textContent = o.sigma.toFixed(2); $('rank').textContent = `${o.rank} of ${plan.masks.length}`;
}
const verdict = (text, state) => { if ($('verdict').textContent !== text) $('verdict').textContent = text; $('verdict').dataset.state = state; };

function show(note = '') {
  const {known, exact, fits, outputs, plan, last} = result, said = judge(result, plan, S.outputs);
  verdict(said.title, exact ? fits : 'wrong');
  const open = outputs.filter((_, i) => plan.outputs[i].sigma === 0), higher = open.every(o => o.fits === 'degree');    // of the outputs whose polynomial is open
  $('why').textContent = why + note + said.text + ' '
    + (known && open.length ? `The table leaves the ${plan.degree < n() ? `degree-${plan.degree} ` : ''}polynomial open (σ min = 0): other circuits${higher ? ', all of higher degree,' : ''} fit it as well as this one. ` : '') + (outputs.some(o => !o.proven) ? CUT_SHORT + ' ' : '');
  const cells = S.truth.flatMap((c, i) => [...c].map((v, r) => [v, outputs[i].table[r]])).filter(([v]) => v !== '?'), good = cells.filter(([v, g]) => +v === g).length;
  $('truth').textContent = whole() ? 'Hide rows or flip bits to see what the fit makes of a partial or noisy table.' : `Against the original table: ${good} of ${cells.length} cells right.`;
  stale(false); paintGrid(); meters(plan, last); scope.settle(last.w[at.bit]); describe();
  const names = S.inputs, item = (label, text, used) => el('p', {className: used ? 'used' : ''}, el('i', {}, label), text);
  $('equations').replaceChildren(...outputs.map((o, i) => el('section', {}, el('h3', {}, S.outputs[i], el('small', {}, o.known ? `${o.known - o.wrong.length} of ${o.known} cells right` : 'nothing specified')), item('DNF', dnfText(o.dnf, names), o.use === 'dnf'), item('ANF', anfText(o.anf, names), o.use === 'anf'))));
  const spec = {name: S.name, inputs: S.inputs, outputs: S.outputs};
  result.v = emitVerilogModule(spec, result); result.tb = emitVerilogTestbench(spec, S);
  $('verilog').innerHTML = highlight(result.v); $('testbench').innerHTML = highlight(result.tb);
  $('owaveform').href = openIn.owaveform(result.v, result.tb);
  drawGates();
}

function drawGates() {
  if (!result || result.stale) return;
  $('schematic').innerHTML = drawSchematic(result.net, S, at.row);
  const g = $('schematic').querySelector('.gate'); if (g) g.tabIndex = 0;
  gateBar();
}
const gateBar = g => { const {INV, AND, OR, XOR} = result.net.gates; $('gatebar').textContent = g ? `${g.dataset.gate}  ${g.dataset.says}` : `${INV} INV · ${AND} AND · ${OR} OR · ${XOR} XOR. Wires show row ${at.row}: ${S.inputs.map((v, j) => `${v}=${(at.row >> j) & 1}`).reverse().join(' ')}`; };

const highlight = v => v.replace(/[&<>]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;'})[c])
  .replace(/(\/\/.*)|("[^"\n]*")|\b(module|endmodule|input|output|wire|reg|integer|assign|task|endtask|begin|end|initial|if|else)\b|(`\w+|\$\w+)/g, (t, c, s, k) => `<span class="${c ? 'c' : s ? 's' : k ? 'k' : 's'}">${t}</span>`);

// What the spectrum says, for a reader who cannot see it.
function describe() {
  const w = scope.weights, top = scope.masks.map((k, i) => [w[i], monomialName(k, S.inputs)]).filter(([v]) => v).sort((a, b) => Math.abs(b[0]) - Math.abs(a[0]));
  $('scope').setAttribute('aria-label', `Walsh spectrum of ${S.outputs[at.bit]}: ${top.length} of ${w.length} weights are not zero. Largest: ${top.slice(0, 5).map(([v, k]) => `${k} ${v.toFixed(3)}`).join(', ')}`);
  card();
}
function pick(k) { if (scope.pick !== k) { scope.pick = k; scope.draw(); } card(); }
const card = () => { const k = scope.pick, w = scope.weights; $('card').textContent = k >= 0 && w ? `${monomialName(scope.masks[k], S.inputs)}  ${w[k].toFixed(4)}` : ''; };

// ---------- the grid ----------
function select(row, bit, focus = true) {
  const old = cellAt(at.row, at.bit), moved = row !== at.row, other = bit !== at.bit; if (old) old.tabIndex = -1;
  at = {row, bit}; const c = cellAt(row, bit); c.tabIndex = 0; if (focus) c.focus();
  if (moved) { for (const r of $('grid').tBodies[0].rows) r.className = r.rowIndex - 1 === row ? 'now' : ''; drawGates(); }
  if (other) { $('bit').value = bit; if (result && !result.stale) { scope.settle(result.last.w[bit]); meters(result.plan, result.last); describe(); } else scope.trail = []; }
}
function setCell(row, bit, v) {
  if (S.cells[bit][row] === v) return;
  const put = list => list.map((c, i) => i === bit ? c.slice(0, row) + v + c.slice(row + 1) : c), clean = whole();
  why = ''; S.cells = put(S.cells); if (clean) S.truth = S.cells;    // once rows are hidden or bits flipped, an edit is to what is seen, not to the original
  change(); $('live').textContent = `${S.outputs[bit]} row ${row} is ${v === '?' ? 'not specified' : v}`;
}
const next = {0: '1', 1: '?', '?': '0'};
$('grid').addEventListener('click', e => { const c = e.target.closest('.cell'); if (c) { select(+c.dataset.row, +c.dataset.bit); setCell(at.row, at.bit, next[S.cells[at.bit][at.row]]); } });
$('grid').addEventListener('focusin', e => { const c = e.target.closest('.cell'); if (c && (+c.dataset.row !== at.row || +c.dataset.bit !== at.bit)) select(+c.dataset.row, +c.dataset.bit, false); });
$('grid').addEventListener('keydown', e => {
  if (!e.target.closest('.cell') || e.metaKey || e.altKey) return;
  const {row, bit} = at, R = 2 ** n() - 1, B = m() - 1, go = (r, b) => select(Math.max(0, Math.min(R, r)), Math.max(0, Math.min(B, b)));
  const move = {ArrowUp: () => go(row - 1, bit), ArrowDown: () => go(row + 1, bit), ArrowLeft: () => go(row, bit - 1), ArrowRight: () => go(row, bit + 1), Home: () => go(e.ctrlKey ? 0 : row, 0), End: () => go(e.ctrlKey ? R : row, B), PageUp: () => go(row - 8, bit), PageDown: () => go(row + 8, bit)}[e.key];
  const v = e.key === ' ' || e.key === 'Enter' ? next[S.cells[bit][row]] : {0: '0', 1: '1', '?': '?', x: '?', X: '?', Delete: '?', Backspace: '?'}[e.key];
  if (move) move(); else if (v && !e.ctrlKey) setCell(row, bit, v); else return;
  e.preventDefault();
});

// ---------- everything else on the page ----------
function resize(ins, outs) {
  const names = (list, k, stem) => { const kept = list.slice(0, k); while (kept.length < k) { let i = kept.length; while (kept.includes(stem + i) || [S.name, ...S.inputs, ...S.outputs].includes(stem + i)) i++; kept.push(stem + i); } return kept; };
  why = ''; const old = S, size = 2 ** ins, cells = Array.from({length: outs}, (_, i) => Array.from({length: size}, (_, r) => old.cells[i]?.[r] ?? '?').join(''));
  const inputs = names(S.inputs, ins, 'x'), outputs = names(S.outputs, outs, 'y');
  load({name: preset(S.name) ? 'circuit' : S.name, inputs, outputs, cells, free: S.free, form: S.form});
}
$('n').onchange = e => resize(+e.target.value, m()); $('m').onchange = e => resize(n(), +e.target.value);
$('preset').onchange = e => { if (e.target.value) why = '', load(structuredClone(preset(e.target.value))); };
$('bit').onchange = e => select(at.row, +e.target.value, false);
$('degree').onchange = e => { S.degree = e.target.value === '' ? undefined : +e.target.value; change(); };
$('free').onchange = e => { S.free = e.target.value === '1'; change(); }; $('form').onchange = e => { S.form = e.target.value; change(); };
$('backend').onchange = e => { backend = e.target.value === 'gpu' ? gpu : cpuBackend; why = ''; change(); };
for (const [id, set] of [['p', v => { S.p = v / 100; }], ['eps', v => { S.eps = v / 100; }], ['seed', v => { S.seed = Math.max(0, Math.min(999999, Math.round(v) || 0)); }]]) $(id).oninput = e => { set(+e.target.value); S.cells = whole() ? S.truth : corrupt(S.truth, S); change(); };

function openTab(name) { tab = name; for (const t of document.querySelectorAll('[role=tab]')) { const on = t.id === 'tab-' + name; t.setAttribute('aria-selected', on); t.tabIndex = on ? 0 : -1; $(t.getAttribute('aria-controls')).hidden = !on; } }
document.querySelector('[role=tablist]').addEventListener('click', e => { const t = e.target.closest('[role=tab]'); if (t) openTab(t.id.slice(4)); });
document.querySelector('[role=tablist]').addEventListener('keydown', e => { const step = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (!step) return; const all = ['logic', 'schematic', 'verilog', 'testbench']; openTab(all[(all.indexOf(tab) + step + 4) % 4]); $('tab-' + tab).focus(); });

$('schematic').addEventListener('mouseover', e => gateBar(e.target.closest('.gate'))); $('schematic').addEventListener('mouseleave', () => gateBar());
$('schematic').addEventListener('focusin', e => { const g = e.target.closest('.gate'); gateBar(g); if (g) $('live').textContent = $('gatebar').textContent; });
$('schematic').addEventListener('keydown', e => { const step = {ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1}[e.key], all = [...$('schematic').querySelectorAll('.gate')], i = all.indexOf(e.target); if (!step || i < 0) return; e.preventDefault(); all[i].tabIndex = -1; const g = all[(i + step + all.length) % all.length]; g.tabIndex = 0; g.focus(); });
$('scope').addEventListener('pointermove', e => pick(scope.at(e.clientX))); $('scope').addEventListener('pointerleave', () => pick(-1));
$('scope').addEventListener('keydown', e => { const step = {ArrowRight: 1, ArrowLeft: -1}[e.key]; if (!step) return; e.preventDefault(); const M = scope.masks.length; pick(scope.pick < 0 ? (step > 0 ? 0 : M - 1) : (scope.pick + step + M) % M); $('live').textContent = $('card').textContent; });

const say = (button, text) => { const old = button.dataset.text ??= button.textContent; button.textContent = text; clearTimeout(button.timer); button.timer = setTimeout(() => { button.textContent = old; }, 1300); };
const copy = async (button, text) => { try { await navigator.clipboard.writeText(text); say(button, 'COPIED'); } catch { say(button, 'NOT ALLOWED'); } };
const save = (name, text) => { const a = el('a', {href: URL.createObjectURL(new Blob([text], {type: 'text/plain'})), download: name}); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000); };
$('share').onclick = e => copy(e.target, location.href);
$('copy').onclick = e => copy(e.target, {logic: () => result.outputs.map((o, i) => `${S.outputs[i]} = ${o.use === 'anf' ? anfText(o.anf, S.inputs) : dnfText(o.dnf, S.inputs)}`).join('\n'), schematic: () => $('schematic').innerHTML, verilog: () => result.v, testbench: () => result.tb}[tab]());
$('saveV').onclick = () => save(S.name + '.v', result.v); $('saveTb').onclick = () => save(S.name + '_tb.v', result.tb); $('csv').onclick = () => save(S.name + '.csv', writeTable(S));

const take = text => { const {note, ...t} = readTable(text, {n: n(), m: m()}); why = note; load(t); $('live').textContent = `Table with ${t.inputs.length} inputs and ${t.outputs.length} outputs. ${note}`; return note; };
$('paste').onclick = () => { $('pasteText').value = ''; $('pasteError').textContent = ''; $('pasteBox').showModal(); $('pasteText').focus(); };
$('pasteGo').onclick = e => { try { take($('pasteText').value); } catch (err) { e.preventDefault(); $('pasteError').textContent = err.message; } };
document.addEventListener('paste', e => {
  if (e.target.closest?.('input, textarea, dialog')) return;
  const text = e.clipboardData.getData('text'); e.preventDefault();
  try { take(text); } catch (err) { $('paste').click(); $('pasteText').value = text; $('pasteError').textContent = err.message; }
});
$('names').onclick = () => { $('nameModule').value = S.name; $('nameIn').value = [...S.inputs].reverse().join(' '); $('nameOut').value = S.outputs.join(' '); $('nameError').textContent = ''; $('nameBox').showModal(); };
$('nameGo').onclick = e => {
  const words = id => $(id).value.split(/[\s,]+/).filter(Boolean), next = {name: $('nameModule').value.trim(), inputs: words('nameIn').reverse(), outputs: words('nameOut')};
  const problem = next.inputs.length !== n() || next.outputs.length !== m() ? `this table has ${n()} inputs and ${m()} outputs` : nameProblem(next);
  if (problem) { e.preventDefault(); $('nameError').textContent = problem; return; }
  Object.assign(S, next); shape(); change();
};

function fromHash() { let t = null; try { t = readHash(location.hash); } catch (e) { why = `${e.message}, so here is a preset. `; } load(t ?? structuredClone(preset('bcd7seg'))); }
addEventListener('hashchange', () => { why = ''; fromHash(); });
function backends() { options($('backend'), [...(gpu ? [['gpu', 'WebGPU']] : []), ['cpu', gpu ? 'JS CPU' : 'JS CPU (no WebGPU)']], backend === cpuBackend ? 'cpu' : 'gpu'); }

$('preset').append(el('option', {value: ''}, 'your table'), ...Object.entries(PRESETS).map(([label, list]) => el('optgroup', {label}, ...list.map(p => el('option', {value: p.name}, p.name)))));
openTab('logic');
try { gpu = await openGpu(); } catch (e) { why = `WebGPU could not start (${e.message}). `; }
if (gpu) backend = gpu;
backends(); fromHash();
