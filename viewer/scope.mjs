// The Walsh spectrum as stems on a phosphor screen: one stem a monomial, in order of degree. Earlier epochs of the fit
// stay on the screen and fade.
import {popcount} from './logic.mjs';

export const monomialName = (mask, inputs) => Array.from({length: inputs.length}, (_, i) => inputs.length - 1 - i).filter(j => (mask >> j) & 1).map(j => inputs[j]).join('·') || '1';

export class Scope {
  constructor(canvas) { this.canvas = canvas; this.trail = []; this.masks = []; this.inputs = []; this.pick = -1; new ResizeObserver(() => this.draw()).observe(canvas); }
  begin(masks, inputs) { if (String(masks) !== String(this.masks)) { this.trail = []; this.pick = -1; } this.masks = masks; this.inputs = inputs; }
  push(w) { this.trail.push(Float64Array.from(w)); if (this.trail.length > 9) this.trail.shift(); this.draw(); }
  settle(w) { this.trail = [Float64Array.from(w)]; this.draw(); }    // the fit is over: no afterglow
  get weights() { return this.trail.at(-1); }
  at(clientX) { const b = this.canvas.getBoundingClientRect(), k = Math.floor((clientX - b.left - 40) / ((b.width - 52) / this.masks.length)); return k >= 0 && k < this.masks.length ? k : -1; }

  draw() {
    const c = this.canvas, r = globalThis.devicePixelRatio || 1, W = c.clientWidth, H = c.clientHeight, g = c.getContext('2d');
    if (!W || !H) return;
    if (c.width !== Math.round(W * r) || c.height !== Math.round(H * r)) { c.width = Math.round(W * r); c.height = Math.round(H * r); }
    g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, W, H); g.font = '10.5px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    const M = this.masks.length, left = 40, step = (W - left - 12) / Math.max(1, M), top = 22, foot = H - 22, mid = (top + foot) / 2;
    const peak = Math.max(0.5, ...this.trail.flatMap(w => Array.from(w, Math.abs))), full = peak > 1 ? peak * 1.05 : peak > 0.5 ? 1 : 0.5, y = v => mid - v / full * (foot - top) / 2, x = k => left + step * (k + 0.5);
    g.textAlign = 'right'; g.textBaseline = 'middle';
    for (const v of [full, full / 2, 0, -full / 2, -full]) { g.strokeStyle = v ? '#1c1c1f' : '#4a4a50'; g.beginPath(); g.moveTo(left, Math.round(y(v)) + 0.5); g.lineTo(W - 12, Math.round(y(v)) + 0.5); g.stroke(); g.fillStyle = '#96969d'; g.fillText(v > 0 ? '+' + +v.toFixed(2) : String(+v.toFixed(2)).replace('-', '−'), left - 6, y(v)); }
    g.textAlign = 'left';
    this.masks.forEach((m, k) => {
      const d = popcount(m); if (k && popcount(this.masks[k - 1]) === d) return;
      if (k) { g.strokeStyle = '#2a2a2e'; g.beginPath(); g.moveTo(left + step * k, 6); g.lineTo(left + step * k, foot); g.stroke(); }
      const size = this.masks.filter(q => popcount(q) === d).length * step, text = size > 64 ? `degree ${d}` : size > 14 ? String(d) : '';
      g.fillStyle = '#96969d'; g.fillText(text, left + step * k + 5, 10);
    });
    if (this.pick >= 0) { g.fillStyle = '#1b1b1d'; g.fillRect(left + step * this.pick, top, step, foot - top); }
    this.trail.forEach((w, age) => {
      const last = age === this.trail.length - 1, glow = last ? 1 : 0.06 + 0.3 * (age / this.trail.length) ** 2;
      g.lineWidth = last ? Math.min(3, Math.max(1.5, step / 5)) : 1; g.strokeStyle = g.fillStyle = `rgba(255,255,255,${glow})`; g.shadowColor = '#fff'; g.shadowBlur = last ? 7 : 0;
      for (let k = 0; k < w.length; k++) {
        if (last && !w[k]) { g.save(); g.shadowBlur = 0; g.fillStyle = '#6a6a70'; g.fillRect(x(k) - 1, mid - 1, 2, 2); g.restore(); continue; }
        g.beginPath(); g.moveTo(x(k), mid); g.lineTo(x(k), y(w[k])); g.stroke();
        g.beginPath(); g.arc(x(k), y(w[k]), last ? Math.min(4, Math.max(2, step / 5)) : 1.5, 0, 7); g.fill();
      }
    });
    g.shadowBlur = 0; g.lineWidth = 1; g.textAlign = 'center'; g.fillStyle = '#b4b4bb';
    const names = this.masks.map(m => monomialName(m, this.inputs));
    if (Math.max(...names.map(s => g.measureText(s).width)) + 6 < step) names.forEach((s, k) => g.fillText(s, x(k), H - 9));
    else if (this.pick >= 0) g.fillText(names[this.pick], Math.max(left + 30, Math.min(W - 60, x(this.pick))), H - 9);
  }
}
