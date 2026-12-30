#!/usr/bin/env node
// Truth table in, Verilog out: node tools/export_rtl.mjs <table.csv | preset> [-o dir] [--name module] [--form auto|dnf|anf] [--free]
// Writes <module>.v and <module>_tb.v, exits 1 if a specified cell does not come out of the logic, and 2 if it refuses.
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs';
import {basename, extname, join} from 'node:path';
import {parseArgs} from 'node:util';
import {anfText, dnfText} from '../viewer/logic.mjs';
import {CUT_SHORT, makePlan, recover, solve, verdict} from '../viewer/solver.mjs';
import {preset, readTable} from '../viewer/table.mjs';
import {emitVerilogModule, emitVerilogTestbench, nameProblem} from '../viewer/verilog.mjs';

const fail = text => { console.error(text); process.exit(2); };
const or = (get, says = '') => { try { return get(); } catch (e) { return fail(says + e.message); } };
const {values: opt, positionals: [from]} = or(() => parseArgs({allowPositionals: true, options: {out: {type: 'string', short: 'o', default: '.'}, name: {type: 'string'}, form: {type: 'string', default: 'auto'}, free: {type: 'boolean'}}}));
if (!from) fail('usage: node tools/export_rtl.mjs <table.csv | preset> [-o dir] [--name module] [--form auto|dnf|anf] [--free]');
if (!['auto', 'dnf', 'anf'].includes(opt.form)) fail('--form takes auto, dnf or anf');
const table = existsSync(from) ? {...or(() => readTable(readFileSync(from, 'utf8')), `${from}: `), name: basename(from, extname(from)).replace(/\W/g, '_')} : preset(from);
if (!table) fail(`${from} is neither a file nor a preset`);
const spec = {...table, name: opt.name ?? table.name}, problem = nameProblem(spec);
if (problem) fail(problem);
const plan = makePlan({n: spec.inputs.length, m: spec.outputs.length, cells: spec.cells});
const logic = recover(plan, await solve(plan), {free: opt.free ?? table.free ?? false, form: opt.form});
if (table.note) console.log(table.note.trim());
or(() => mkdirSync(opt.out, {recursive: true}));
for (const [file, text] of [[`${spec.name}.v`, emitVerilogModule(spec, logic)], [`${spec.name}_tb.v`, emitVerilogTestbench(spec, spec)]]) { or(() => writeFileSync(join(opt.out, file), text)); console.log(join(opt.out, file)); }
logic.outputs.forEach((o, i) => console.log(`${spec.outputs[i]} = ${o.use === 'anf' ? anfText(o.anf, spec.inputs) : dnfText(o.dnf, spec.inputs)}`));
const {title, text} = verdict(logic, plan, spec.outputs);
console.log(`${logic.exact ? title : `NOT EXACT: ${title}`}\n${text}`);
if (logic.outputs.some(o => !o.proven)) console.log(CUT_SHORT);
process.exit(logic.exact ? 0 : 1);
