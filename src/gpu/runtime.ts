/**
 * WebGPU forward pass of the Nemotron Decision backbone (Ministral 3, bidirectional).
 *
 * One `forward` call runs any number of independent sequences packed into one token
 * batch. Per-token tags select the attention pattern (see `attentionShader`), and only
 * the readout rows go through the final norm and the label-token head.
 */

import type { Manifest, TensorEntry } from "../manifest.ts";
import {
  attentionShader,
  embedShader,
  gatherShader,
  headShader,
  MATMUL_TILE,
  matmulShader,
  ropeShader,
  rmsNormShader,
  type MatmulEpilogue,
} from "./kernels.ts";

export interface ProgressEvent {
  file: string;
  loadedBytes: number;
  totalBytes: number;
}

export interface RuntimeOptions {
  /** Use this device instead of requesting one. */
  device?: GPUDevice;
  powerPreference?: GPUPowerPreference;
  onProgress?: (event: ProgressEvent) => void;
  /** Rows per MLP chunk; bounds the intermediate activation buffer. Default 1024. */
  mlpChunkRows?: number;
}

/** A packed batch of sequences for one forward pass. */
export interface ForwardBatch {
  inputIds: ArrayLike<number>;
  positionIds: ArrayLike<number>;
  /** Per token: `group << 16 | segment`. Tokens attend only within their group. */
  tags: ArrayLike<number>;
  /** Per token: `[start, end)` token range of its group. */
  groupRanges: ArrayLike<number>;
  /** Token indices whose hidden states are scored. */
  readoutRows: number[];
  /** Whether state tokens (segment 0) attend to question segments. */
  stateSeesAll: boolean;
}

interface QuantWeight {
  q: GPUBuffer;
  s: GPUBuffer;
  n: number;
  k: number;
  bits: 3 | 4 | 8;
}

interface Layer {
  attnNorm: GPUBuffer;
  mlpNorm: GPUBuffer;
  qkv: QuantWeight;
  o: QuantWeight;
  gateUp: QuantWeight;
  down: QuantWeight;
}

interface Scratch {
  capacity: number;
  readouts: number;
  ids: GPUBuffer;
  cs: GPUBuffer;
  qScale: GPUBuffer;
  tags: GPUBuffer;
  ranges: GPUBuffer;
  x: GPUBuffer;
  xn: GPUBuffer;
  qkv: GPUBuffer;
  attn: GPUBuffer;
  act: GPUBuffer;
  readIndex: GPUBuffer;
  g: GPUBuffer;
  gn: GPUBuffer;
  logits: GPUBuffer;
  staging: GPUBuffer;
  bindGroups: Map<string, GPUBindGroup>;
}

const STORAGE = 0x80 | 0x08 | 0x04; // STORAGE | COPY_DST | COPY_SRC
const UNIFORM = 0x40 | 0x08; // UNIFORM | COPY_DST

function grid(workgroups: number): [number, number] {
  if (workgroups <= 65535) return [Math.max(1, workgroups), 1];
  const y = Math.ceil(workgroups / 65535);
  return [Math.ceil(workgroups / y), y];
}

function align(n: number, to: number): number {
  return Math.ceil(n / to) * to;
}

export async function requestDevice(powerPreference: GPUPowerPreference = "high-performance"): Promise<GPUDevice> {
  const gpu = (globalThis.navigator as Navigator | undefined)?.gpu;
  if (!gpu) throw new Error("WebGPU is not available in this environment");
  const adapter = await gpu.requestAdapter({ powerPreference });
  if (!adapter) throw new Error("no WebGPU adapter found");
  const limits = adapter.limits;
  return adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize,
      maxBufferSize: limits.maxBufferSize,
      maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize,
      maxStorageBuffersPerShaderStage: Math.min(limits.maxStorageBuffersPerShaderStage, 8),
    },
  });
}

export class DecisionRuntime {
  readonly device: GPUDevice;
  readonly manifest: Manifest;
  private readonly cfg: Manifest["model"];
  private readonly qkvN: number;
  private readonly attnRows: number;
  private readonly mlpChunkRows: number;
  private readonly pipelines = new Map<string, GPUComputePipeline>();
  private readonly uniforms = new Map<string, GPUBuffer>();
  private embed: { start: number; rows: number; w: QuantWeight }[] = [];
  private layers: Layer[] = [];
  private finalNorm!: GPUBuffer;
  private headRows!: GPUBuffer;
  private readonly invFreq: Float32Array;
  private scratch: Scratch | null = null;
  private queue: Promise<unknown> = Promise.resolve();
  private readonly ownsDevice: boolean;

  private constructor(device: GPUDevice, manifest: Manifest, options: RuntimeOptions, ownsDevice: boolean) {
    this.device = device;
    this.manifest = manifest;
    this.ownsDevice = ownsDevice;
    this.cfg = manifest.model;
    const { numHeads, numKvHeads, headDim } = this.cfg;
    this.qkvN = (numHeads + 2 * numKvHeads) * headDim;
    // 16 query rows per attention workgroup need ~18 KB of workgroup memory.
    this.attnRows = device.limits.maxComputeWorkgroupStorageSize >= 32768 ? 16 : 8;
    this.mlpChunkRows = align(options.mlpChunkRows ?? 1024, 64);
    this.invFreq = Float32Array.from(manifest.rope.invFreq);
  }

  static async create(
    manifest: Manifest,
    readFile: (name: string) => Promise<ArrayBuffer>,
    options: RuntimeOptions = {},
  ): Promise<DecisionRuntime> {
    const device = options.device ?? (await requestDevice(options.powerPreference));
    const runtime = new DecisionRuntime(device, manifest, options, !options.device);
    try {
      await runtime.load(readFile, options.onProgress);
    } catch (error) {
      runtime.destroy();
      throw error;
    }
    return runtime;
  }

  private async load(readFile: (name: string) => Promise<ArrayBuffer>, onProgress?: (e: ProgressEvent) => void) {
    const m = this.manifest;
    const byFile = new Map<string, [string, TensorEntry][]>();
    for (const [name, entry] of Object.entries(m.tensors)) {
      if (!byFile.has(entry.file)) byFile.set(entry.file, []);
      byFile.get(entry.file)!.push([name, entry]);
    }
    const maxBinding = this.device.limits.maxStorageBufferBindingSize;
    const buffers = new Map<string, GPUBuffer>();
    const totalBytes = m.files.reduce((n, f) => n + f.byteLength, 0);
    let loadedBytes = 0;
    for (const file of m.files) {
      const data = await readFile(file.name);
      if (data.byteLength !== file.byteLength) {
        throw new Error(`${file.name}: expected ${file.byteLength} bytes, got ${data.byteLength}`);
      }
      for (const [name, entry] of byFile.get(file.name) ?? []) {
        const size = align(entry.byteLength, 4);
        if (size > maxBinding) {
          throw new Error(`${name} (${size} bytes) exceeds this device's storage binding limit (${maxBinding})`);
        }
        const buffer = this.device.createBuffer({ label: name, size, usage: STORAGE, mappedAtCreation: true });
        new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data, entry.offset, entry.byteLength));
        buffer.unmap();
        buffers.set(name, buffer);
      }
      loadedBytes += file.byteLength;
      onProgress?.({ file: file.name, loadedBytes, totalBytes });
    }
    const quant = (name: string): QuantWeight => {
      const entry = m.tensors[`${name}.q`];
      const [n, k] = entry.shape;
      const bits = Number(entry.dtype.slice(1)) as 3 | 4 | 8;
      return { q: buffers.get(`${name}.q`)!, s: buffers.get(`${name}.s`)!, n, k, bits };
    };
    this.embed = m.embedding.chunks.map((c) => ({ start: c.start, rows: c.rows, w: quant(c.tensor) }));
    this.layers = Array.from({ length: this.cfg.numLayers }, (_, i) => ({
      attnNorm: buffers.get(`layers.${i}.attn_norm`)!,
      mlpNorm: buffers.get(`layers.${i}.mlp_norm`)!,
      qkv: quant(`layers.${i}.qkv`),
      o: quant(`layers.${i}.o`),
      gateUp: quant(`layers.${i}.gate_up`),
      down: quant(`layers.${i}.down`),
    }));
    this.finalNorm = buffers.get("final_norm")!;
    this.headRows = buffers.get(m.head.tensor)!;
  }

  /** The largest token batch this device's buffer limits allow. */
  get maxTokens(): number {
    const limit = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize);
    const widest = Math.max(this.qkvN, this.cfg.numHeads * this.cfg.headDim, this.cfg.hiddenSize);
    return Math.floor(limit / (widest * 4));
  }

  private pipeline(key: string, code: () => string): GPUComputePipeline {
    let p = this.pipelines.get(key);
    if (!p) {
      const module = this.device.createShaderModule({ label: key, code: code() });
      p = this.device.createComputePipeline({ label: key, layout: "auto", compute: { module, entryPoint: "main" } });
      this.pipelines.set(key, p);
    }
    return p;
  }

  /** A persistent 32-byte uniform buffer, rewritten with `fields` (u32 unless `f32` lists the index). */
  private uniform(key: string, fields: number[], f32: number[] = []): GPUBuffer {
    let buffer = this.uniforms.get(key);
    if (!buffer) {
      buffer = this.device.createBuffer({ label: `uniform ${key}`, size: 32, usage: UNIFORM });
      this.uniforms.set(key, buffer);
    }
    const data = new ArrayBuffer(32);
    const view = new DataView(data);
    fields.forEach((v, i) => (f32.includes(i) ? view.setFloat32(i * 4, v, true) : view.setUint32(i * 4, v, true)));
    this.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  private ensureScratch(tokens: number, readouts: number): Scratch {
    const s = this.scratch;
    if (s && s.capacity >= tokens && s.readouts >= readouts) return s;
    if (tokens > this.maxTokens) {
      throw new Error(`${tokens} tokens exceed this device's limit of ${this.maxTokens} tokens per batch`);
    }
    this.destroyScratch();
    const capacity = align(Math.max(tokens, s?.capacity ?? 0), 256);
    const R = align(Math.max(readouts, s?.readouts ?? 0, 16), 16);
    const { hiddenSize: H, intermediateSize: I, numHeads, headDim } = this.cfg;
    const nHead = this.manifest.head.tokenIds.length;
    const chunk = Math.min(capacity, this.mlpChunkRows);
    const make = (label: string, bytes: number, usage = STORAGE) =>
      this.device.createBuffer({ label, size: align(Math.max(bytes, 16), 16), usage });
    this.scratch = {
      capacity,
      readouts: R,
      ids: make("ids", capacity * 4),
      cs: make("rope", capacity * headDim * 4),
      qScale: make("qscale", capacity * 4),
      tags: make("tags", capacity * 4),
      ranges: make("ranges", capacity * 8),
      x: make("x", capacity * H * 4),
      xn: make("xn", capacity * H * 4),
      qkv: make("qkv", capacity * this.qkvN * 4),
      attn: make("attn", capacity * numHeads * headDim * 4),
      act: make("act", chunk * I * 4),
      readIndex: make("readout index", R * 4),
      g: make("readout hidden", R * H * 4),
      gn: make("readout normed", R * H * 4),
      logits: make("logits", R * nHead * 4),
      staging: make("staging", R * nHead * 4, 0x01 | 0x08), // MAP_READ | COPY_DST
      bindGroups: new Map(),
    };
    return this.scratch;
  }

  private destroyScratch() {
    const s = this.scratch;
    if (!s) return;
    for (const value of Object.values(s)) {
      if (value && typeof value === "object" && "destroy" in value) (value as GPUBuffer).destroy();
    }
    this.scratch = null;
  }

  private bindGroup(key: string, pipeline: GPUComputePipeline, buffers: GPUBuffer[]): GPUBindGroup {
    const cache = this.scratch!.bindGroups;
    let group = cache.get(key);
    if (!group) {
      group = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
      cache.set(key, group);
    }
    return group;
  }

  private dispatch(pass: GPUComputePassEncoder, pipeline: GPUComputePipeline, group: GPUBindGroup, x: number, y = 1) {
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y);
  }

  private matmul(
    pass: GPUComputePassEncoder,
    key: string,
    epilogue: MatmulEpilogue,
    x: GPUBuffer,
    w: QuantWeight,
    y: GPUBuffer,
    uniform: GPUBuffer,
    rows: number,
  ) {
    const pipeline = this.pipeline(`matmul-${w.bits}-${epilogue}`, () => matmulShader(w.bits, epilogue));
    const group = this.bindGroup(key, pipeline, [x, w.q, w.s, y, uniform]);
    this.dispatch(pass, pipeline, group, Math.ceil(w.n / MATMUL_TILE.BN), Math.ceil(rows / MATMUL_TILE.BM));
  }

  /** Run one packed batch; returns label-token logits `[readoutRows.length, head.tokenIds.length]`. */
  forward(batch: ForwardBatch): Promise<Float32Array> {
    const run = this.queue.then(() => this.forwardNow(batch));
    this.queue = run.catch(() => undefined);
    return run;
  }

  private async forwardNow(batch: ForwardBatch): Promise<Float32Array> {
    const L = batch.inputIds.length;
    const R = batch.readoutRows.length;
    if (!L || !R) throw new Error("a forward batch needs tokens and readout rows");
    const s = this.ensureScratch(L, R);
    const { hiddenSize: H, intermediateSize: I, numHeads, numKvHeads, headDim, rmsNormEps } = this.cfg;
    const half = headDim / 2;
    const nHead = this.manifest.head.tokenIds.length;
    const q = this.device.queue;

    // Per-token inputs. RoPE tables follow Transformers' float32 computation.
    const cs = new Float32Array(2 * L * half);
    const qScale = new Float32Array(L);
    const { attentionScaling, llama4ScalingBeta, originalMaxPositionEmbeddings } = this.manifest.rope;
    for (let t = 0; t < L; t++) {
      const p = batch.positionIds[t];
      for (let i = 0; i < half; i++) {
        const f = Math.fround(Math.fround(p) * this.invFreq[i]);
        cs[t * half + i] = Math.fround(Math.cos(f)) * attentionScaling;
        cs[(L + t) * half + i] = Math.fround(Math.sin(f)) * attentionScaling;
      }
      qScale[t] = 1 + llama4ScalingBeta * Math.log(1 + Math.floor(p / originalMaxPositionEmbeddings));
    }
    q.writeBuffer(s.ids, 0, Uint32Array.from(batch.inputIds));
    q.writeBuffer(s.cs, 0, cs);
    q.writeBuffer(s.qScale, 0, qScale);
    q.writeBuffer(s.tags, 0, Uint32Array.from(batch.tags));
    q.writeBuffer(s.ranges, 0, Uint32Array.from(batch.groupRanges));
    q.writeBuffer(s.readIndex, 0, Uint32Array.from(batch.readoutRows));

    const uNorm = this.uniform("norm", [H, L, rmsNormEps], [2]);
    const uQkv = this.uniform("qkv", [L, this.qkvN, H, 0, 0]);
    const uO = this.uniform("o", [L, H, numHeads * headDim, 0, 0]);
    const uRope = this.uniform("rope", [L, numHeads, numKvHeads, this.qkvN]);
    const uAttn = this.uniform("attn", [L, numHeads, numKvHeads, batch.stateSeesAll ? 1 : 0, 1 / Math.sqrt(headDim), this.qkvN], [4]);
    const chunk = Math.min(s.capacity, this.mlpChunkRows);
    const chunks: { index: number; start: number; rows: number; up: GPUBuffer; down: GPUBuffer }[] = [];
    for (let start = 0, index = 0; start < L; start += chunk, index++) {
      const rows = Math.min(chunk, L - start);
      chunks.push({
        index,
        start,
        rows,
        up: this.uniform(`up${index}`, [rows, 2 * I, H, start, 0]),
        down: this.uniform(`down${index}`, [rows, H, I, 0, start]),
      });
    }

    // Embeddings.
    let encoder = this.device.createCommandEncoder();
    let pass = encoder.beginComputePass();
    const embedBits = this.manifest.quantization.embedBits;
    const embedPipeline = this.pipeline(`embed-${embedBits}`, () => embedShader(embedBits));
    this.embed.forEach((c, i) => {
      const u = this.uniform(`embed${i}`, [L, H, c.start, c.rows]);
      const group = this.bindGroup(`embed${i}`, embedPipeline, [s.ids, c.w.q, c.w.s, s.x, u]);
      this.dispatch(pass, embedPipeline, group, ...grid(Math.ceil((L * H) / (32 / embedBits) / 64)));
    });

    const norm = this.pipeline("rmsnorm", rmsNormShader);
    const rope = this.pipeline(`rope-${headDim}`, () => ropeShader(headDim));
    const attn = this.pipeline(`attn-${headDim}-${this.attnRows}`, () => attentionShader(headDim, this.attnRows));
    const ropeAndAttention = (p: GPUComputePassEncoder) => {
      this.dispatch(p, rope, this.bindGroup("rope", rope, [s.qkv, s.cs, s.qScale, uRope]),
        ...grid(Math.ceil((L * (numHeads + numKvHeads) * half) / 64)));
      this.dispatch(p, attn, this.bindGroup("attn", attn, [s.qkv, s.tags, s.ranges, s.attn, uAttn]),
        Math.ceil(L / this.attnRows), numHeads);
    };
    const submit = () => {
      pass.end();
      q.submit([encoder.finish()]);
      encoder = this.device.createCommandEncoder();
      pass = encoder.beginComputePass();
    };

    this.layers.forEach((layer, i) => {
      if (this.debugLayerLimit !== null && i >= this.debugLayerLimit) return;
      this.dispatch(pass, norm, this.bindGroup(`n1-${i}`, norm, [s.x, layer.attnNorm, s.xn, uNorm]), ...grid(L));
      this.matmul(pass, `qkv-${i}`, "store", s.xn, layer.qkv, s.qkv, uQkv, L);
      ropeAndAttention(pass);
      this.matmul(pass, `o-${i}`, "residual", s.attn, layer.o, s.x, uO, L);
      this.dispatch(pass, norm, this.bindGroup(`n2-${i}`, norm, [s.x, layer.mlpNorm, s.xn, uNorm]), ...grid(L));
      for (const c of chunks) {
        this.matmul(pass, `up-${i}-${c.index}`, "swiglu", s.xn, layer.gateUp, s.act, c.up, c.rows);
        this.matmul(pass, `down-${i}-${c.index}`, "residual", s.act, layer.down, s.x, c.down, c.rows);
      }
      submit(); // per layer, to keep command buffers short
    });

    // Readout rows only: gather, final norm, label-token logits.
    const gather = this.pipeline("gather", gatherShader);
    const uGather = this.uniform("gather", [R, H]);
    this.dispatch(pass, gather, this.bindGroup("gather", gather, [s.x, s.readIndex, s.g, uGather]), ...grid(Math.ceil((R * H) / 64)));
    const uFinal = this.uniform("final-norm", [H, R, rmsNormEps], [2]);
    this.dispatch(pass, norm, this.bindGroup("final-norm", norm, [s.g, this.finalNorm, s.gn, uFinal]), ...grid(R));
    const head = this.pipeline("head", headShader);
    const uHead = this.uniform("head", [R, nHead, H]);
    this.dispatch(pass, head, this.bindGroup("head", head, [s.gn, this.headRows, s.logits, uHead]), nHead, R);
    pass.end();
    encoder.copyBufferToBuffer(s.logits, 0, s.staging, 0, R * nHead * 4);
    q.submit([encoder.finish()]);

    await s.staging.mapAsync(0x0001, 0, R * nHead * 4); // GPUMapMode.READ
    const out = new Float32Array(s.staging.getMappedRange(0, R * nHead * 4).slice(0));
    s.staging.unmap();
    return out;
  }

  /** Debugging aid: stop forward passes after this many decoder layers. */
  debugLayerLimit: number | null = null;

  /** Debugging aid: read back `count` floats of a scratch buffer (`x`, `qkv`, `attn`, ...). */
  async debugRead(name: "x" | "xn" | "qkv" | "attn" | "act" | "g" | "gn" | "logits", count: number): Promise<Float32Array> {
    const src = this.scratch?.[name];
    if (!src) throw new Error("no scratch buffers yet");
    const staging = this.device.createBuffer({ size: count * 4, usage: 0x01 | 0x08 });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(src, 0, staging, 0, count * 4);
    this.device.queue.submit([encoder.finish()]);
    await staging.mapAsync(0x0001);
    const out = new Float32Array(staging.getMappedRange().slice(0));
    staging.destroy();
    return out;
  }

  destroy() {
    this.destroyScratch();
    const destroyQuant = (w: QuantWeight) => {
      w.q.destroy();
      w.s.destroy();
    };
    for (const c of this.embed) destroyQuant(c.w);
    for (const l of this.layers) {
      l.attnNorm.destroy();
      l.mlpNorm.destroy();
      [l.qkv, l.o, l.gateUp, l.down].forEach(destroyQuant);
    }
    this.finalNorm?.destroy();
    this.headRows?.destroy();
    for (const u of this.uniforms.values()) u.destroy();
    if (this.ownsDevice) this.device.destroy();
  }
}
