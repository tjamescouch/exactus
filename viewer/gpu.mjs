// Runs the fit on WebGPU: the same stages as cpuBackend in solver.mjs, one workgroup an output, in float32.
import wgsl from './exactus.wgsl.mjs';

export async function openGpu() {
  const adapter = await globalThis.navigator?.gpu?.requestAdapter();
  if (!adapter) return null;
  const device = await adapter.requestDevice(), module = device.createShaderModule({code: wgsl});
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) throw new Error(`WGSL line ${errors[0].lineNum}: ${errors[0].message}`);
  const visibility = GPUShaderStage.COMPUTE, types = ['uniform', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage'];
  const group = device.createBindGroupLayout({entries: types.map((type, binding) => ({binding, visibility, buffer: {type}}))}), layout = device.createPipelineLayout({bindGroupLayouts: [group]});
  const [fitStep, predict] = await Promise.all(['exactusFitStep', 'exactusPredict'].map(entryPoint => device.createComputePipelineAsync({layout, compute: {module, entryPoint}})));
  const label = [adapter.info?.vendor, adapter.info?.architecture, adapter.info?.description].filter(Boolean).join(' ');
  let lost = null; device.lost.then(i => { lost = i.message || 'device lost'; });

  return {name: 'WebGPU', label, device, open(plan) {
    const m = plan.outputs.length, n = 2 ** plan.n, M = plan.masks.length, {STORAGE, UNIFORM, COPY_DST, COPY_SRC, MAP_READ} = GPUBufferUsage;
    const buffer = (size, usage) => device.createBuffer({size, usage}), word = 64 * 4;
    const plans = buffer(48, UNIFORM | COPY_DST), outs = buffer(8 * m, STORAGE | COPY_DST), masks = buffer(word, STORAGE | COPY_DST), rows = buffer(word * m, STORAGE | COPY_DST), target = buffer(word * m, STORAGE | COPY_DST);
    const weights = buffer(word * m, STORAGE | COPY_DST | COPY_SRC), logits = buffer(word * m, STORAGE | COPY_SRC), back = buffer(2 * word * m, MAP_READ | COPY_DST);
    const all = [plans, outs, masks, rows, target, weights, logits, back];
    const bind = device.createBindGroup({layout: group, entries: all.slice(0, 7).map((buffer, binding) => ({binding, resource: {buffer}}))});
    const put = (b, data) => device.queue.writeBuffer(b, 0, data), perOutput = (Kind, f) => { const a = new Kind(64 * m); plan.outputs.forEach((o, i) => a.set(f(o, i), 64 * i)); return a; };
    put(masks, Uint32Array.from(plan.masks)); put(rows, perOutput(Uint32Array, o => o.rows)); if (plan.weights) put(weights, perOutput(Float32Array, (_, i) => plan.weights[i]));
    return {
      async begin(stage, targets) {
        const o = new ArrayBuffer(8 * m), u = new Uint32Array(o), f = new Float32Array(o);
        plan.outputs.forEach((p, i) => { u[2 * i] = p.rows.length; f[2 * i + 1] = stage.lr[i]; });
        put(outs, o); put(target, perOutput(Float32Array, (_, i) => targets[i]));
      },
      async step({first, last}, epochs, tau) {
        const p = new ArrayBuffer(48), u = new Uint32Array(p), f = new Float32Array(p);
        u.set([m, M, first, last, epochs, plan.batch ?? 0]); f.set([plan.lam, plan.gmax, tau], 6); u[9] = n; put(plans, p);
        const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
        pass.setBindGroup(0, bind); pass.setPipeline(fitStep); pass.dispatchWorkgroups(m); pass.setPipeline(predict); pass.dispatchWorkgroups(m); pass.end();
        encoder.copyBufferToBuffer(weights, 0, back, 0, word * m); encoder.copyBufferToBuffer(logits, 0, back, word * m, word * m);
        device.queue.submit([encoder.finish()]);
        await back.mapAsync(GPUMapMode.READ);
        if (lost) throw new Error(lost);
        const a = new Float32Array(back.getMappedRange()), take = (at, size) => plan.outputs.map((_, i) => Float64Array.from(a.subarray(at + 64 * i, at + 64 * i + size))), r = {w: take(0, M), yhat: take(64 * m, n)};
        back.unmap();
        return r;
      },
      close() { all.forEach(b => b.destroy()); },
    };
  }};
}
