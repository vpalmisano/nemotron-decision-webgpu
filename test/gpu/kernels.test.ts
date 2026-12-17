// Kernel unit tests against CPU references. Run with: deno test --allow-read --allow-env test/gpu/
import { matmulShader, attentionShader, MATMUL_TILE, type MatmulEpilogue } from "../../src/gpu/kernels.ts";

const adapter = await navigator.gpu.requestAdapter();
const device = await adapter!.requestDevice({
  requiredLimits: { maxComputeWorkgroupStorageSize: adapter!.limits.maxComputeWorkgroupStorageSize },
});
const errors: string[] = [];
device.addEventListener("uncapturederror", (e: any) => errors.push(e.error.message));

function rng(seed: number) {
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

function storage(data: ArrayBufferView | number) {
  const size = typeof data === "number" ? data : Math.ceil(data.byteLength / 4) * 4;
  const buffer = device.createBuffer({ size: Math.max(size, 16), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  if (typeof data !== "number") device.queue.writeBuffer(buffer, 0, data as any);
  return buffer;
}

function uniform(values: number[], f32: number[] = []) {
  const data = new DataView(new ArrayBuffer(32));
  values.forEach((v, i) => (f32.includes(i) ? data.setFloat32(i * 4, v, true) : data.setUint32(i * 4, v, true)));
  const buffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, data.buffer);
  return buffer;
}

async function run(code: string, buffers: GPUBuffer[], grid: [number, number], out: GPUBuffer, floats: number) {
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "main" } });
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
  const staging = device.createBuffer({ size: floats * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, group);
  pass.dispatchWorkgroups(...grid);
  pass.end();
  enc.copyBufferToBuffer(out, 0, staging, 0, floats * 4);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const result = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  if (errors.length) throw new Error(errors.join("\n"));
  return result;
}

function f16(x: number): number {
  const f = new Float32Array([x]);
  const u = new Uint32Array(f.buffer)[0];
  const sign = (u >> 16) & 0x8000;
  let exp = ((u >> 23) & 0xff) - 127 + 15;
  let mant = (u >> 13) & 0x3ff;
  if (exp <= 0) return sign;
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | mant;
}
function f16ToF32(h: number): number {
  const e = (h >> 10) & 0x1f, m = h & 0x3ff, s = h & 0x8000 ? -1 : 1;
  return e === 0 ? s * m * 2 ** -24 : s * (1 + m / 1024) * 2 ** (e - 15);
}

function quantized(n: number, k: number, bits: 3 | 4 | 8, rand: () => number) {
  const qmax = (1 << (bits - 1)) - 1;
  const words = new Uint32Array((n * k * bits) / 32);
  const scalesH = new Uint16Array(Math.ceil((n * k) / 32 / 2) * 2);
  const w = new Float32Array(n * k);
  for (let row = 0; row < n; row++) for (let g = 0; g < k / 32; g++) {
    const sh = f16(0.01 + rand() * 0.05);
    scalesH[row * (k / 32) + g] = sh;
    const s = f16ToF32(sh);
    for (let j = 0; j < 32; j++) {
      const idx = row * k + g * 32 + j;
      const q = Math.floor(rand() * (2 * qmax + 2)) - qmax - 1;
      w[idx] = q * s;
      const u = q & ((1 << bits) - 1);
      if (bits === 3) {
        // Per group of 32: two words of low 2-bit planes (16 codes each), one word of high bits.
        const base = (row * k) / 32 * 3 + g * 3;
        words[base + (j >> 4)] |= ((u & 3) << ((j & 15) * 2)) >>> 0;
        words[base + 2] |= ((u >> 2) << j) >>> 0;
      } else {
        const vpw = 32 / bits;
        words[idx / vpw | 0] |= (u << ((idx % vpw) * bits)) >>> 0;
      }
    }
  }
  return { words, scales: new Uint32Array(scalesH.buffer), w };
}

for (const bits of [3, 4, 8] as const) for (const epilogue of ["store", "residual", "swiglu"] as MatmulEpilogue[]) {
  Deno.test(`matmul q${bits} ${epilogue}`, async () => {
    const rand = rng(bits * 7 + epilogue.length);
    const M = 70, N = 192, K = 96, xRow = 3, yRow = 5; // N not a multiple of the 128-wide tile
    const X = Float32Array.from({ length: (M + xRow) * K }, () => rand() * 2 - 1);
    const { words, scales, w } = quantized(N, K, bits, rand);
    const outCols = epilogue === "swiglu" ? N / 2 : N;
    const Y0 = Float32Array.from({ length: (M + yRow) * outCols }, () => rand());
    const yBuf = storage(Y0);
    const got = await run(matmulShader(bits, epilogue), [storage(X), storage(words), storage(scales), yBuf, uniform([M, N, K, xRow, yRow])],
      [Math.ceil(N / MATMUL_TILE.BN), Math.ceil(M / MATMUL_TILE.BM)], yBuf, Y0.length);
    const silu = (x: number) => x / (1 + Math.exp(-x));
    let worst = 0;
    for (let m = 0; m < M; m++) {
      const dot = (n: number) => { let s = 0; for (let k = 0; k < K; k++) s += X[(xRow + m) * K + k] * w[n * K + k]; return s; };
      for (let c = 0; c < outCols; c++) {
        const idx = (yRow + m) * outCols + c;
        const want = epilogue === "swiglu" ? silu(dot(2 * c)) * dot(2 * c + 1) : epilogue === "residual" ? Y0[idx] + dot(c) : dot(c);
        worst = Math.max(worst, Math.abs(got[idx] - want) / Math.max(1, Math.abs(want)));
      }
    }
    if (worst > 1e-4) throw new Error(`max error ${worst}`);
    // Rows outside [yRow, yRow + M) are untouched.
    for (let i = 0; i < yRow * outCols; i++) if (got[i] !== Y0[i]) throw new Error(`row ${i} overwritten`);
  });
}

for (const rows of [8, 16]) for (const stateSeesAll of [0, 1]) {
  Deno.test(`attention rows=${rows} stateSeesAll=${stateSeesAll}`, async () => {
    if (rows === 16 && device.limits.maxComputeWorkgroupStorageSize < 32768) return;
    const rand = rng(rows + stateSeesAll);
    const HD = 64, nh = 4, nkv = 2, stride = (nh + 2 * nkv) * HD;
    // Two groups: a packed read (state 0..9, questions 10..14 and 15..29) and a plain read 30..44.
    const L = 45;
    const tags = new Uint32Array(L), ranges = new Uint32Array(2 * L);
    for (let t = 0; t < L; t++) {
      const group = t < 30 ? 0 : 1;
      const seg = t < 10 ? 0 : t < 15 ? 1 : t < 30 ? 2 : 0;
      tags[t] = (group << 16) | seg;
      ranges[2 * t] = group ? 30 : 0;
      ranges[2 * t + 1] = group ? 45 : 30;
    }
    const qkv = Float32Array.from({ length: L * stride }, () => rand() * 4 - 2);
    const out = storage(L * nh * HD * 4);
    const scale = 1 / Math.sqrt(HD);
    const got = await run(attentionShader(HD, rows), [storage(qkv), storage(tags), storage(ranges), out, uniform([L, nh, nkv, stateSeesAll, scale, stride], [4])],
      [Math.ceil(L / rows), nh], out, L * nh * HD);
    let worst = 0;
    for (let q = 0; q < L; q++) for (let h = 0; h < nh; h++) {
      const kvh = Math.floor(h / (nh / nkv));
      const scores: number[] = [], keys: number[] = [];
      for (let k = 0; k < L; k++) {
        const qt = tags[q], kt = tags[k];
        const ok = (qt >> 16) === (kt >> 16) && ((kt & 0xffff) === 0 || (qt & 0xffff) === (kt & 0xffff) || (stateSeesAll && (qt & 0xffff) === 0));
        if (!ok) continue;
        let s = 0;
        for (let d = 0; d < HD; d++) s += qkv[q * stride + h * HD + d] * qkv[k * stride + (nh + kvh) * HD + d];
        scores.push(s * scale); keys.push(k);
      }
      const mx = Math.max(...scores);
      const p = scores.map((s) => Math.exp(s - mx));
      const sum = p.reduce((a, b) => a + b, 0);
      for (let d = 0; d < HD; d++) {
        let o = 0;
        keys.forEach((k, i) => (o += (p[i] / sum) * qkv[k * stride + (nh + nkv + kvh) * HD + d]));
        worst = Math.max(worst, Math.abs(got[q * nh * HD + h * HD + d] - o));
      }
    }
    if (worst > 1e-4) throw new Error(`max error ${worst}`);
  });
}
