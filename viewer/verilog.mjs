// IEEE 1364-2005 Verilog from recovered logic: a combinational module, and a testbench that checks itself.
// spec: {name, inputs: [names, input 0 first], outputs: [names, output 0 first]}

const KEYWORDS = new Set(`always and assign automatic begin buf bufif0 bufif1 case casex casez cell cmos config deassign default defparam design disable edge else end endcase endconfig endfunction endgenerate endmodule endprimitive endspecify endtable endtask event for force forever fork function generate genvar highz0 highz1 if ifnone incdir include initial inout input instance integer join large liblist library localparam macromodule medium module nand negedge nmos nor noshowcancelled not notif0 notif1 or output parameter pmos posedge primitive pull0 pull1 pulldown pullup pulsestyle_onevent pulsestyle_ondetect rcmos real realtime reg release repeat rnmos rpmos rtran rtranif0 rtranif1 scalared showcancelled signed small specify specparam strong0 strong1 supply0 supply1 table task time tran tranif0 tranif1 tri tri0 tri1 triand trior trireg unsigned use uwire vectored wait wand weak0 weak1 while wire wor xnor xor
  bit break byte checker class const constraint continue do enum export extends final import int interface logic longint modport new null package packed priority program property pure rand return sequence shortint static string struct super this typedef union unique var virtual void`.split(/\s+/));

// Why these names cannot be used, or null. SystemVerilog's words are refused too, since most tools read .v files as either.
export function nameProblem({name, inputs, outputs}) {
  const seen = new Set();
  for (const n of [name, ...inputs, ...outputs]) {
    if (!/^[A-Za-z_][A-Za-z0-9_$]*$/.test(n)) return `"${n}" is not a Verilog name: use letters, digits and _, starting with a letter`;
    if (KEYWORDS.has(n)) return `"${n}" is a word Verilog keeps for itself`;
    if (seen.has(n)) return `"${n}" is used twice`;
    seen.add(n);
  }
  return null;
}

// x0, x1, x2, ... become one port x[2:0]; any other names are ports of their own, listed as the table shows them.
function ports(names, taken, flip = false) {
  const stem = names[0].match(/^([A-Za-z_]+)0$/)?.[1];
  const bus = names.length > 1 && stem && !KEYWORDS.has(stem) && !taken.includes(stem) && names.every((n, i) => n === stem + i);
  return bus ? {decl: k => [`${k} [${names.length - 1}:0] ${stem}`], refs: names.map((_, i) => `${stem}[${i}]`), nets: [stem], whole: stem}
    : {decl: k => (flip ? [...names].reverse() : names).map(n => `${k} ${n}`), refs: names, nets: names, whole: names.length > 1 ? `{${[...names].reverse().join(', ')}}` : names[0]};
}
const bothPorts = spec => {
  const problem = nameProblem(spec); if (problem) throw new Error(problem);
  const x = ports(spec.inputs, [spec.name, ...spec.outputs], true);
  return {x, y: ports(spec.outputs, [spec.name, ...x.nets])};
};

export function emitVerilogModule(spec, logic) {
  const {x, y} = bothPorts(spec), {net, known, wrong} = logic;
  const lit = l => (l.not ? '~' : '') + x.refs[l.input];
  const expr = o => {
    if ('constant' in o) return `1'b${o.constant}`;
    const parts = o.terms.map(t => t.map(lit).join(' & ')), many = parts.length > 1;
    const body = parts.map((p, i) => many && o.terms[i].length > 1 ? `(${p})` : p).join(parts.join('').length > 70 ? `\n    ${o.op === 'XOR' ? '^' : '|'} ` : o.op === 'XOR' ? ' ^ ' : ' | ');
    return o.invert ? `~(${body})` : body;
  };
  return `// Recovered from a truth table by exactus. ${known === 0 ? 'No cell of the table was specified.' : wrong ? `WARNING: ${wrong} of the ${known} specified cells do NOT match this logic.` : `All ${known} specified cells match.`}
\`timescale 1ns/1ps
module ${spec.name} (
${[...x.decl('input  wire'), ...y.decl('output wire')].map(d => '  ' + d).join(',\n')}
);
${net.outputs.map((o, i) => `  assign ${y.refs[i]} = ${expr(o)};`).join('\n')}
endmodule
`;
}

// Applies every input in turn and checks the cells of the table that are 0 or 1; a '?' is never checked.
// table: {cells: [one string of 2^n characters per output]}
export function emitVerilogTestbench(spec, {cells}) {
  const {x, y} = bothPorts(spec), n = spec.inputs.length, m = spec.outputs.length, taken = new Set([spec.name, ...x.nets, ...y.nets]);
  const own = base => { while (taken.has(base)) base = 'tb_' + base; taken.add(base); return base; };
  const tb = own(spec.name + '_tb'), check = own('check'), errors = own('errors'), checks = own('checks'), dut = own('dut'), stim = own('stim'), want = own('want'), care = own('care');
  const word = f => `${m}'b${Array.from({length: m}, (_, i) => f(m - 1 - i)).join('')}`;
  const rows = Array.from({length: 2 ** n}, (_, r) => `    ${check}(${n}'b${r.toString(2).padStart(n, '0')}, ${word(i => cells[i][r] === '1' ? 1 : 0)}, ${word(i => cells[i][r] === '?' ? 0 : 1)});`);
  const connect = p => p.nets.map(v => `.${v}(${v})`);
  return `// Checks ${spec.name} against every specified cell of its truth table; cells left open are not checked.
\`timescale 1ns/1ps
module ${tb};
${[...x.decl('reg '), ...y.decl('wire')].map(d => `  ${d};`).join('\n')}
  integer ${errors};
  integer ${checks};

  ${spec.name} ${dut} (${[...connect(x), ...connect(y)].join(', ')});

  task ${check};
    input [${n - 1}:0] ${stim};
    input [${m - 1}:0] ${want};
    input [${m - 1}:0] ${care};
    begin
      ${x.whole} = ${stim};
      #5;
      ${checks} = ${checks} + 1;
      if (((${y.whole} ^ ${want}) & ${care}) !== ${m}'b${'0'.repeat(m)}) begin
        ${errors} = ${errors} + 1;
        $display("FAIL inputs=%b outputs=%b expected=%b checked=%b", ${stim}, ${y.whole}, ${want}, ${care});
      end
      #5;
    end
  endtask

  initial begin
    $dumpfile("${tb}.vcd");
    $dumpvars(0, ${tb});
    ${errors} = 0;
    ${checks} = 0;
    // inputs ${spec.inputs.slice().reverse().join(' ')}; outputs ${spec.outputs.slice().reverse().join(' ')}
${rows.join('\n')}
    if (${errors} == 0) $display("PASS: %0d rows, ${cells.join('').replaceAll('?', '').length} specified cells", ${checks});
    else $display("FAILED: %0d of %0d rows", ${errors}, ${checks});
    $finish;
  end
endmodule
`;
}
