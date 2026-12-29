// Draws the netlist of logic.mjs as an SVG. Every input is a rail down the left side, with a second rail for its
// complement where one is used; products take what they need from the rails, and each output gathers its own products.
const esc = s => s.replace(/[&<>"]/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;'})[c]);
const PITCH = 13, RAIL = 24, TOP = 62;

const bubble = (x, y) => `<circle class="body" cx="${x + 4}" cy="${y}" r="4"/>`;
const bodies = {
  AND: (x, y, h) => `M${x} ${y - h}h16a${h} ${h} 0 0 1 0 ${2 * h}h-16z`,
  OR: (x, y, h) => `M${x} ${y - h}q22 0 ${16 + h} ${h}q-${h - 6} ${h} -${16 + h} ${h}q12 -${h} 0 -${2 * h}z`,
};

// row: the inputs to light the wires for, or null.
export function drawSchematic(net, {inputs, outputs}, row = null) {
  const n = net.inputs, order = Array.from({length: n}, (_, i) => n - 1 - i), bit = j => (row >> j) & 1, lit = v => row === null ? '' : v ? ' on' : ' off';
  const rails = new Map(); let x = 26;
  for (const j of order) { rails.set(`${j},false`, x); x += RAIL; if (net.inverted.includes(j)) { rails.set(`${j},true`, x); x += RAIL; } }
  const gateX = x + 18, sumX = gateX + 84, invX = sumX + 58, endX = invX + 46, wires = [], gates = [], dots = [];
  const wire = (d, v) => wires.push(`<path class="wire${lit(v)}" d="${d}"/>`);
  const gate = (kind, d, says, v, extra = '') => gates.push(`<g class="gate${lit(v)}" tabindex="-1" data-gate="${kind}" data-says="${esc(says)}"><title>${kind}: ${esc(says)}</title><path class="body" d="${d}"/>${extra}</g>`);
  const name = l => (l.not ? '¬' : '') + inputs[l.input], value = l => bit(l.input) ^ +l.not;
  let y = TOP;
  net.outputs.forEach((o, i) => {
    y += 12;
    if ('constant' in o) {
      gates.push(`<text class="pin" x="${sumX}" y="${y + 4}">${o.constant}</text>`); wire(`M${sumX + 12} ${y}H${endX}`, o.constant);
      gates.push(`<text class="port" x="${endX + 6}" y="${y + 4}" data-port="${esc(outputs[i])}">${esc(outputs[i])}</text>`); y += 24; return;
    }
    const mids = [], values = [], single = o.terms.length === 1;
    for (const t of o.terms) {
      const pins = t.map((_, k) => y + k * PITCH), mid = (pins[0] + pins.at(-1)) / 2, v = +t.every(l => value(l));
      t.forEach((l, k) => { const rx = rails.get(`${l.input},${l.not}`); wire(`M${rx} ${pins[k]}H${t.length > 1 ? gateX : sumX}`, value(l)); dots.push(`<circle class="dot${lit(value(l))}" cx="${rx}" cy="${pins[k]}" r="2.6"/>`); });
      if (t.length > 1) {
        const h = Math.max(10, Math.min(16, t.length * PITCH / 2));
        gate('AND', bodies.AND(gateX, mid, h) + (pins.at(-1) - pins[0] > 2 * h ? `M${gateX} ${pins[0] - 4}V${pins.at(-1) + 4}` : ''), t.map(name).join(' · '), v);
        wire(`M${gateX + 16 + h} ${mid}H${sumX}`, v);
      }
      mids.push(mid); values.push(v); y = pins.at(-1) + 24;
    }
    let mid = (mids[0] + mids.at(-1)) / 2, v = o.op === 'XOR' ? values.reduce((a, b) => a ^ b) : +values.some(Boolean), from = sumX;
    if (!single) {
      const extra = o.op === 'XOR' ? `<path class="line" d="M${sumX - 6} ${mid - 14}q12 14 0 28"/>` : '';
      gate(o.op, bodies.OR(sumX, mid, 14) + `M${sumX} ${mids[0] - 4}V${mid - 14}M${sumX} ${mid + 14}V${mids.at(-1) + 4}`, `${o.terms.length} inputs, to ${outputs[i]}`, v, extra);
      from = sumX + 30;
    }
    if (o.invert) { v ^= 1; wire(`M${from} ${mid}H${invX}`, v ^ 1); gate('INV', `M${invX} ${mid - 8}l14 8l-14 8z`, `to ${outputs[i]}`, v, bubble(invX + 14, mid)); from = invX + 22; }
    wire(`M${from} ${mid}H${endX}`, v);
    gates.push(`<text class="port${lit(v)}" x="${endX + 6}" y="${mid + 4}" data-port="${esc(outputs[i])}">${esc(outputs[i])}${row === null ? '' : ' = ' + v}</text>`);
    y += 8;
  });
  const foot = y - 12;
  for (const j of order) {
    const rx = rails.get(`${j},false`), nx = rails.get(`${j},true`);
    wires.unshift(`<path class="wire rail${lit(bit(j))}" d="M${rx} 22V${foot}"/>`);
    gates.push(`<text class="port${lit(bit(j))}" text-anchor="middle" x="${rx}" y="14">${esc(inputs[j].length > 5 ? inputs[j].slice(0, 4) + '…' : inputs[j])}</text>`);
    if (nx) {
      wires.unshift(`<path class="wire rail${lit(1 - bit(j))}" d="M${nx} 54V${foot}"/>`); wire(`M${rx} 28H${nx}V32`, bit(j)); dots.push(`<circle class="dot${lit(bit(j))}" cx="${rx}" cy="28" r="2.6"/>`);
      gate('INV', `M${nx - 7} 32h14l-7 13z`, `¬${inputs[j]}`, 1 - bit(j), bubble(nx - 4, 49));
    }
  }
  const width = endX + 24 + 7 * Math.max(...outputs.map(s => s.length + 4)), height = foot + 14, {INV, AND, OR, XOR} = net.gates;
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}" role="group" aria-label="Gate schematic: ${INV} INV, ${AND} AND, ${OR} OR, ${XOR} XOR">${wires.join('')}${dots.join('')}${gates.join('')}</svg>`;
}
