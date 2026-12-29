// The fit: which rows, which monomials, how many epochs, in what order. The arithmetic is in the kernels lowered from
// sel/exactus.sel; a backend (cpuBackend here, gpu.mjs for WebGPU) runs them.
import {design, exactusFitStep, exactusPredict, row_loss} from './exactus.sel.mjs';
import {cutLogits, extract, gramEigenvalues, netlist, popcount} from './logic.mjs';

export const LIMITS = {inputs: 6, outputs: 8};
const lex = (a, b) => { const low = (a ^ b) & -(a ^ b); return a & low ? -1 : 1; };    // the set with the earliest input the other lacks comes first
export const monomials = (n, degree = n) => Array.from({length: 2 ** n}, (_, m) => m).filter(m => popcount(m) <= degree).sort((a, b) => popcount(a) - popcount(b) || (a === b ? 0 : lex(a, b)));

// spec: {n, m, cells: [one string of 2^n characters 0, 1 or ? per output], degree, tau, lam, gmax}
//
// One stage a degree, each fitting what the lower degrees left over; then one stage with every monomial at once, which
// a partial table needs because the degrees are no longer orthogonal on it. tau defaults to a sixteenth of the smallest
// weight a Boolean function of n inputs can have, so shrinking alone can never flip a row of a complete fit.
export function makePlan({n, m, cells, degree = n, tau, lam = 1e-4, gmax = 10}) {
  if (!(n >= 1 && n <= LIMITS.inputs) || !(m >= 1 && m <= LIMITS.outputs)) throw new Error(`exactus takes 1 to ${LIMITS.inputs} inputs and 1 to ${LIMITS.outputs} outputs`);
  if (cells.length !== m || cells.some(c => c.length !== 2 ** n || /[^01?]/.test(c))) throw new Error(`each of the ${m} outputs needs ${2 ** n} cells of 0, 1 or ?`);
  degree = Math.max(0, Math.min(n, degree)); tau ??= 2 ** -(n + 3);
  const masks = monomials(n, degree), cache = new Map();
  const spectrum = (rows, first, last) => {
    const key = `${rows},${first},${last}`;
    if (!cache.has(key)) cache.set(key, rows.length ? gramEigenvalues(design(rows, masks.slice(first, last))) : [0]);
    return cache.get(key);
  };
  const outputs = cells.map(c => {
    const rows = [...c].flatMap((v, r) => v === '?' ? [] : [r]), eig = spectrum(rows, 0, masks.length), rank = rows.length ? eig.filter(v => v > 1e-9 * eig.at(-1)).length : 0;
    return {rows, y: rows.map(r => c[r] === '1' ? 1 : -1), rank, sigma: rank < masks.length ? 0 : Math.sqrt(eig[0])};
  });
  const stage = (name, first, last, epochs, chunk, speed) => ({name, first, last, epochs, chunk, lr: outputs.map(o => speed / (2 * spectrum(o.rows, first, last).at(-1) / Math.max(1, o.rows.length) + lam))});
  const stages = Array.from({length: degree + 1}, (_, d) => stage(`degree ${d}`, masks.findIndex(k => popcount(k) === d), masks.findLastIndex(k => popcount(k) === d) + 1, 32, 8, 0.25));
  stages.push(stage('all degrees', 0, masks.length, 256, 64, 1));
  return {n, m, cells, degree, tau, lam, gmax, masks, outputs, stages, epochs: stages.reduce((s, t) => s + t.epochs, 0)};
}

export const cpuBackend = {
  name: 'JS CPU',
  open(plan) {
    const all = Array.from({length: 2 ** plan.n}, (_, r) => r), w = plan.outputs.map(() => new Float64Array(plan.masks.length));
    let target;
    return {
      async begin(stage, targets) { target = targets; },
      async step({first, last, lr}, epochs, tau) {
        plan.outputs.forEach((o, i) => w[i].set(exactusFitStep(o.rows, target[i], plan.masks.slice(first, last), w[i].slice(first, last), {epochs, lr: lr[i], lam: plan.lam, gmax: plan.gmax, tau}), first));
        return {w: w.map(v => v.slice()), yhat: w.map(v => exactusPredict(all, plan.masks, v))};
      },
      close() {},
    };
  },
};

// Yields {epoch, epochs, stage, w, yhat, mse} as the fit goes; the last one has done: true.
export async function* fit(plan, backend) {
  const run = await backend.open(plan);
  try {
    let epoch = 0, yhat = plan.outputs.map(() => new Float64Array(2 ** plan.n)), w;
    for (const stage of plan.stages) {
      const joint = stage === plan.stages.at(-1);
      await run.begin(stage, plan.outputs.map((o, i) => o.y.map((y, k) => joint ? y : y - yhat[i][o.rows[k]])));
      for (let at = 0; at < stage.epochs; at += stage.chunk) {
        const end = at + stage.chunk >= stage.epochs;
        ({w, yhat} = await run.step(stage, stage.chunk, end && stage.last > 1 ? plan.tau : 0));
        epoch += stage.chunk;
        const mse = plan.outputs.map((o, i) => o.rows.reduce((s, r, k) => s + row_loss(yhat[i][r], o.y[k]), 0) / Math.max(1, o.rows.length));
        yield {epoch, epochs: plan.epochs, stage: stage.name, w, yhat, mse, done: joint && end};
      }
    }
  } finally { run.close(); }
}

export async function solve(plan, backend = cpuBackend) { let last; for await (last of fit(plan, backend)); return last; }

// The gates the fit stands for, checked cell by cell against what was asked for. `exact` is true only if every 0 and 1
// of the table comes out of the gates, and there is at least one.
export function recover(plan, {yhat}, {free = false, form = 'auto'} = {}) {
  const outputs = plan.cells.map((c, i) => { const {cut, bits} = cutLogits(yhat[i], c); return {cut, bits, ...extract(plan.n, bits, c, free, form)}; });
  const known = outputs.reduce((s, o) => s + o.known, 0), wrong = outputs.reduce((s, o) => s + o.wrong.length, 0);
  const logic = {n: plan.n, outputs, known, wrong, exact: known > 0 && wrong === 0};
  return {...logic, net: netlist(logic)};
}
