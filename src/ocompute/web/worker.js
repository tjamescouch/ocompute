// Runs one stage of a ring job: WebGPU when it can, plain JavaScript when not.
// Its Content-Security-Policy lets it reach no network at all.
'use strict';
const TYPES = { f32: Float32Array, f64: Float64Array, i32: Int32Array, u32: Uint32Array };
let device = null, info = { gpu: false, adapter: 'javascript' };

async function init(allowGpu) {
  if (allowGpu && navigator.gpu) {
    try {
      const a = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (a) {
        const L = a.limits;
        device = await a.requestDevice({ requiredLimits: { maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize } });
        device.lost.then(() => { device = null; });
        info = {
          gpu: true, adapter: [a.info?.vendor, a.info?.architecture].filter(Boolean).join(' ') || 'webgpu', f16: a.features.has('shader-f16'),
          maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize,
          maxComputeWorkgroupsPerDimension: L.maxComputeWorkgroupsPerDimension,
        };
      }
    } catch (e) { info.why = String(e); }
  }
  const t = performance.now();
  let x = 1;
  for (let i = 0; i < 2e6; i++) x = Math.fround(x * 1.0000001 + 1e-9);
  info.jsOps = 4e6 / Math.max(performance.now() - t, 0.05) * (x ? 1e3 : 1e3); // per second
  return info;
}

const width = (t) => (t === 'f64' ? 8 : 4);

function invocations(steps) {
  let n = 0;
  for (const s of steps) n += s.body ? s.turns * invocations(s.body) : s.size;
  return n;
}

async function run(stage, arrays, quota) {
  const p = stage.js || stage.wgsl;
  const bytes = p.buffers.reduce((n, b) => n + b.size * width(b.type), 0);
  if (bytes > quota.bytes) throw new Error(`quota: this stage needs ${bytes} bytes, over this peer's ${quota.bytes}`);
  const n = invocations(p.steps);
  if (n > quota.invocations) throw new Error(`quota: this stage runs ${n} kernel invocations, over this peer's ${quota.invocations}`);
  if (device && stage.wgsl && stage.wgsl.buffers.every((b) => b.size * 4 <= device.limits.maxStorageBufferBindingSize)) {
    try { return [await gpu(stage.wgsl, arrays), 'webgpu', '']; } catch (e) {
      if (!stage.js) throw e;
      return [js(stage.js, arrays), 'js', String(e).slice(0, 300)];
    }
  }
  if (!stage.js) throw new Error('this stage needs WebGPU, which this peer lacks');
  return [js(stage.js, arrays), 'js', device ? '' : 'no WebGPU on this peer'];
}

// u1 travels as bytes and is computed on as 32-bit words.
const widen = (a, type) => (a instanceof TYPES[type] ? a : TYPES[type].from(a));
const initial = (b, arrays) => (b.input >= 0 ? widen(arrays[b.input], b.type) : b.init ? TYPES[b.type].from(b.init) : null);
const finish = (a, o) => (o.wire === 'uint8' ? Uint8Array.from(a) : a);

function js(p, arrays) {
  const env = p.buffers.map((b) => initial(b, arrays) || new TYPES[b.type](b.size));
  const fns = new Map();
  const walk = (steps) => {
    for (const s of steps) {
      if (s.body) {
        for (let t = 0; t < s.turns; t++) {
          env[s.counter] = Int32Array.of(t);
          walk(s.body);
          for (const [a, b] of s.swaps) [env[a], env[b]] = [env[b], env[a]];
        }
      } else {
        if (!fns.has(s.name)) fns.set(s.name, new Function('B', 'lo', 'hi', `${p.header}\n${s.source}`));
        fns.get(s.name)([...s.reads.map((r) => env[r]), env[s.write]], 0, s.size);
      }
    }
  };
  walk(p.steps);
  return p.outputs.map((o) => finish(env[o.buffer], o));
}

async function gpu(p, arrays) {
  const d = device, U = GPUBufferUsage, made = [];
  const buffer = (size, data) => {
    const b = d.createBuffer({ size: Math.max(4, size * 4), usage: U.STORAGE | U.COPY_SRC | U.COPY_DST, mappedAtCreation: !!data });
    if (data) { new data.constructor(b.getMappedRange()).set(data); b.unmap(); }
    made.push(b);
    return b;
  };
  d.pushErrorScope('validation');
  d.pushErrorScope('out-of-memory');
  try {
    const env = p.buffers.map((b) => buffer(b.size, initial(b, arrays)));
    const pipes = new Map();
    const collect = (steps) => steps.flatMap((s) => (s.body ? collect(s.body) : [s]));
    await Promise.all(collect(p.steps).map(async (s) => {
      const module = d.createShaderModule({ code: p.header + s.source });
      pipes.set(s.name, await d.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }));
    }));
    let enc = d.createCommandEncoder(), count = 0;
    const flush = async () => { d.queue.submit([enc.finish()]); await d.queue.onSubmittedWorkDone(); enc = d.createCommandEncoder(); };
    const walk = async (steps) => {
      for (const s of steps) {
        if (s.body) {
          for (let t = 0; t < s.turns; t++) {
            // A new counter each turn: earlier passes are still waiting to run.
            env[s.counter] = buffer(1, Int32Array.of(t));
            await walk(s.body);
            for (const [a, b] of s.swaps) [env[a], env[b]] = [env[b], env[a]];
          }
          continue;
        }
        const pipe = pipes.get(s.name), pass = enc.beginComputePass();
        pass.setPipeline(pipe);
        pass.setBindGroup(0, d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [...s.reads, s.write].map((r, i) => ({ binding: i, resource: { buffer: env[r] } })) }));
        const groups = Math.ceil(s.size / 64), gx = Math.min(groups, 65535);
        pass.dispatchWorkgroups(gx, Math.ceil(groups / gx));
        pass.end();
        if (++count % 256 === 0) await flush();
      }
    };
    await walk(p.steps);
    const back = p.outputs.map((o) => {
      const size = Math.max(4, o.size * 4), b = d.createBuffer({ size, usage: U.MAP_READ | U.COPY_DST });
      made.push(b);
      enc.copyBufferToBuffer(env[o.buffer], 0, b, 0, size);
      return b;
    });
    d.queue.submit([enc.finish()]);
    await Promise.all(back.map((b) => b.mapAsync(GPUMapMode.READ)));
    return p.outputs.map((o, i) => finish(new TYPES[p.buffers[o.buffer].type](back[i].getMappedRange().slice(0, o.size * 4)), o));
  } finally {
    const errors = [await d.popErrorScope(), await d.popErrorScope()].filter(Boolean);
    for (const b of made) b.destroy();
    if (errors.length) throw new Error(`webgpu: ${errors[0].message}`);
  }
}

onmessage = async ({ data: m }) => {
  try {
    if (m.init) return postMessage({ id: m.id, info: await init(m.gpu) });
    const t = performance.now();
    const [out, kind, note] = await run(m.stage, m.arrays, m.quota);
    postMessage({ id: m.id, out, kind, note, ms: performance.now() - t }, [...new Set(out.map((a) => a.buffer))]);
  } catch (e) { postMessage({ id: m.id, error: String(e.message || e).slice(0, 1000) }); }
};
