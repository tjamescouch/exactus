// What the Python tests ask of the viewer's modules, in Node and in Chrome alike.
import {exactusFitStep, exactusPredict} from '../viewer/exactus.sel.mjs';
import {extract, evalAnf, evalDnf, minimalCover, primeImplicants} from '../viewer/logic.mjs';
import {cpuBackend, makePlan, recover, solve} from '../viewer/solver.mjs';
import {corrupt, readHash, readTable, writeHash, writeTable} from '../viewer/table.mjs';
import {emitVerilogModule, emitVerilogTestbench} from '../viewer/verilog.mjs';

const all = n => Array.from({length: 2 ** n}, (_, r) => r);
export const ops = {
  async recover(j, backend) {
    const plan = makePlan(j), last = await solve(plan, backend), r = recover(plan, last, j), spec = {name: j.name ?? 'dut', inputs: j.inputs ?? all(6).slice(0, j.n).map(i => 'x' + i), outputs: j.outputs ?? all(3).slice(0, j.m).map(i => 'y' + i)};
    return {exact: r.exact, unspecified: r.unspecified, fits: r.fits, known: r.known, wrong: r.wrong, w: last.w.map(v => [...v]), yhat: last.yhat.map(v => [...v]), sigma: plan.outputs.map(o => o.sigma), rank: plan.outputs.map(o => o.rank), masks: plan.masks,
      tables: r.outputs.map(o => o.table.join('')), dnf: r.outputs.map(o => all(j.n).map(x => evalDnf(o.dnf, x)).join('')), anf: r.outputs.map(o => all(j.n).map(x => evalAnf(o.anf, x)).join('')), terms: r.outputs.map(o => o.dnf.length), proven: r.outputs.every(o => o.proven),
      v: emitVerilogModule(spec, r), tb: emitVerilogTestbench(spec, j)};
  },
  // Of each output: how many cells are open, how many circuits of the capped degree match (2 stands for more), and what the gates are among them.
  async circuits(j, backend) {
    const plan = makePlan(j), r = recover(plan, await solve(plan, backend), j);
    return r.outputs.map((o, i) => ({sigma: plan.outputs[i].sigma, open: o.open, low: o.low, fits: o.fits, table: o.table.join('')}));
  },
  // Some epochs of one batch schedule from given weights: every backend has to walk the same path.
  async steps(j, backend) {
    const {n, rows, target, masks, w0, epochs, batch, lr, lam, gmax, tau} = j;
    if (backend === cpuBackend) { const w = exactusFitStep(rows, target, masks, w0, {epochs, batch, lr, lam, gmax, tau}); return {w: [...w], yhat: [...exactusPredict(all(n), masks, w)]}; }
    const run = await backend.open({n, masks, outputs: [{rows}], lam, gmax, batch, weights: [w0]});
    try { await run.begin({lr: [lr]}, [target]); const {w, yhat} = await run.step({first: 0, last: masks.length}, epochs, tau); return {w: [...w[0]], yhat: [...yhat[0]]}; } finally { run.close(); }
  },
  // The ANF terms and literals of each output when its ? cells are free, from the table itself.
  anf: j => j.cells.map(c => { const o = extract(j.n, Uint8Array.from(c, v => +(v === '1')), c, true, 'anf'); return {terms: o.anf.length, literals: o.anf.reduce((s, m) => s + m.toString(2).replaceAll('0', '').length, 0), table: o.table.join(''), dnf: all(j.n).map(x => evalDnf(o.dnf, x)).join(''), wrong: o.wrong.length, proven: o.proven}; }),
  cover: j => { const c = minimalCover(primeImplicants(j.n, j.on, j.dc), j.on); return {count: c.terms.length, proven: c.proven, table: all(j.n).map(x => evalDnf(c.terms, x)).join('')}; },
  read: j => { const t = readTable(j.text, j); return {note: t.note, inputs: t.inputs, outputs: t.outputs, cells: t.cells, again: readTable(writeTable(t)).cells, link: readHash(writeHash(t)).cells}; },
  hash: j => readHash(j.hash),
  corrupt: j => corrupt(j.cells, j),
};
export async function run(jobs, backend = cpuBackend) {
  const results = {};
  for (const [name, j] of Object.entries(jobs)) try { results[name] = await ops[j.op](j, backend); } catch (e) { results[name] = {error: e.message}; }
  return results;
}
