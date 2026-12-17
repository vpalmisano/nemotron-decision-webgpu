/**
 * WGSL compute kernels. All activations are f32; weights are int4/int8 group-quantized
 * (group size 32, f16 scales packed two per u32) as written by the Python export.
 *
 * Large 1-D launches use 2-D grids; kernels recover the flat index with
 * `@builtin(num_workgroups)`.
 */

export const GROUP = 32;

const FLAT_INDEX = /* wgsl */ `
fn flatIndex(wg: vec3u, nwg: vec3u, lid: u32) -> u32 {
  return (wg.x + wg.y * nwg.x) * 64u + lid;
}
`;

function scaleFn(name: string): string {
  return /* wgsl */ `
fn ${name}Scale(i: u32) -> f32 {
  let pair = unpack2x16float(${name}[i >> 1u]);
  return select(pair.x, pair.y, (i & 1u) == 1u);
}`;
}

/** Embedding gather for one row chunk of the quantized table. */
export function embedShader(bits: 4 | 8): string {
  const vpw = 32 / bits;
  return /* wgsl */ `
struct Params { tokens: u32, hidden: u32, rowStart: u32, rows: u32 }
@group(0) @binding(0) var<storage, read> ids: array<u32>;
@group(0) @binding(1) var<storage, read> Wq: array<u32>;
@group(0) @binding(2) var<storage, read> Ws: array<u32>;
@group(0) @binding(3) var<storage, read_write> X: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;
${FLAT_INDEX}
${scaleFn("Ws")}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let wordsPerRow = P.hidden / ${vpw}u;
  let gid = flatIndex(wg, nwg, li);
  if (gid >= P.tokens * wordsPerRow) { return; }
  let t = gid / wordsPerRow;
  let w = gid % wordsPerRow;
  let id = ids[t];
  if (id < P.rowStart || id >= P.rowStart + P.rows) { return; }
  let row = id - P.rowStart;
  let word = Wq[row * wordsPerRow + w];
  let s = WsScale(row * (P.hidden / ${GROUP}u) + (w * ${vpw}u) / ${GROUP}u);
  for (var j = 0u; j < ${vpw}u; j++) {
    X[t * P.hidden + w * ${vpw}u + j] = f32(extractBits(i32(word), j * ${bits}u, ${bits}u)) * s;
  }
}`;
}

/** RMSNorm of `rows` rows: one workgroup per row. */
export function rmsNormShader(): string {
  return /* wgsl */ `
struct Params { hidden: u32, rows: u32, eps: f32, _pad: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partial: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let row = wg.x + wg.y * nwg.x;
  if (row >= P.rows) { return; }
  let base = row * P.hidden;
  var sum = 0.0;
  for (var i = li; i < P.hidden; i += 256u) {
    let v = X[base + i];
    sum += v * v;
  }
  partial[li] = sum;
  workgroupBarrier();
  for (var stride = 128u; stride > 0u; stride >>= 1u) {
    if (li < stride) { partial[li] += partial[li + stride]; }
    workgroupBarrier();
  }
  let inv = inverseSqrt(partial[0] / f32(P.hidden) + P.eps);
  for (var i = li; i < P.hidden; i += 256u) {
    Y[base + i] = W[i] * (X[base + i] * inv);
  }
}`;
}

export type MatmulEpilogue = "store" | "residual" | "swiglu";

/** Matmul tile: BM token rows x BN output columns per workgroup, K step BK. */
export const MATMUL_TILE = { BM: 32, BN: 128, BK: 16, TM: 4, TN: 8 } as const;

const range = (n: number) => [...Array(n).keys()];

/**
 * Y[M, N] = X[M, K] · W[N, K]^T with a quantized W.
 *
 * 32×128 output tile per workgroup (128 threads, 4×8 outputs each), K step 16, 10 KB of
 * workgroup memory. The code is generated fully unrolled with vec4 accumulators:
 * private arrays indexed in loops spill to memory on some drivers, and dynamic
 * component stores into workgroup vec4 arrays miscompile on some WGSL-to-Metal paths,
 * so every workgroup store writes a whole vec4.
 *
 * Epilogues: store; residual (Y += result, in place); swiglu (W rows interleave gate
 * and up, Y[M, N/2] = silu(gate) * up).
 *
 * Weight codes: int4/int8 pack 8/4 two's-complement codes per u32. int3 uses 3 words per
 * group of 32: two words of low 2-bit planes (16 codes each) and one word of high bits.
 */
export function matmulShader(bits: 3 | 4 | 8, epilogue: MatmulEpilogue): string {
  const { BM, BN, BK, TM, TN } = MATMUL_TILE;
  const TX = BN / TN;
  const T = TX * (BM / TM);
  const vpw = bits === 3 ? 8 : 32 / bits; // codes decoded per load unit (one u32 word for int4/int8)
  const xUnits = (BM / 4) * BK; // vec4 = 4 rows at one k
  const wUnits = (BN / 4) * (BK / vpw); // 4 rows x vpw codes
  const guard = (units: number) => (units % T ? `if (idx < ${units}u)` : "");

  const xLoad = range(Math.ceil(xUnits / T)).map((i) => /* wgsl */ `
    { let idx = li + ${i * T}u;
      ${guard(xUnits)} {
        let mq = idx % ${BM / 4}u;
        let k = idx / ${BM / 4}u;
        let r0 = m0 + mq * 4u;
        let base = (P.xRow + r0) * P.K + k0 + k;
        xs[k * ${BM / 4}u + mq] = vec4f(${range(4).map((r) => `select(0.0, X[base + ${r}u * P.K], r0 + ${r}u < P.M)`).join(", ")});
      } }`).join("");

  const wLoad = range(Math.ceil(wUnits / T)).map((i) => /* wgsl */ `
    { let idx = li + ${i * T}u;
      ${guard(wUnits)} {
        let nq = idx % ${BN / 4}u;
        let wi = idx / ${BN / 4}u;
        let c0 = min(n0 + nq * 4u, P.N - 4u);${bits === 3 ? `
        // int3: this unit decodes codes [wi * 8, wi * 8 + 8) of the 16 at k0 (half of a group).
        let g = k0 / ${GROUP}u;
        let half = (k0 / 16u) & 1u;
        let wb = c0 * wordsPerRow + g * 3u;
        let lo = vec4u(${range(4).map((r) => `Wq[wb + half + ${r}u * wordsPerRow]`).join(", ")});
        let hi = vec4u(${range(4).map((r) => `Wq[wb + 2u + ${r}u * wordsPerRow]`).join(", ")}) >> vec4u(half * 16u + wi * 8u);
        let s = vec4f(${range(4).map((r) => `WsScale(c0 * groupsPerRow + g + ${r}u * groupsPerRow)`).join(", ")});
        let los = lo >> vec4u(wi * 16u);
        ${range(vpw).map((j) => `{ let v = vec4i(extractBits(los, ${2 * j}u, 2u) | (extractBits(hi, ${j}u, 1u) << vec4u(2u))); ws[(wi * ${vpw}u + ${j}u) * ${BN / 4}u + nq] = vec4f((v ^ vec4i(4)) - vec4i(4)) * s; }`).join("\n        ")}` : `
        let wb = c0 * wordsPerRow + k0 / ${vpw}u + wi;
        let sb = c0 * groupsPerRow + (k0 + wi * ${vpw}u) / ${GROUP}u;
        let w = vec4i(${range(4).map((r) => `i32(Wq[wb + ${r}u * wordsPerRow])`).join(", ")});
        let s = vec4f(${range(4).map((r) => `WsScale(sb + ${r}u * groupsPerRow)`).join(", ")});
        ${range(vpw).map((j) => `ws[(wi * ${vpw}u + ${j}u) * ${BN / 4}u + nq] = vec4f(extractBits(w, ${j * bits}u, ${bits}u)) * s;`).join("\n        ")}`}
      } }`).join("");

  const acc = (i: number, j: number) => `c${i}_${j}`;
  const inner = [
    ...range(TM / 4).map((i) => `let a${i} = xs[k * ${BM / 4}u + lid.y * ${TM / 4}u + ${i}u];`),
    ...range(TN / 4).map((j) => `let b${j} = ws[k * ${BN / 4}u + lid.x * ${TN / 4}u + ${j}u];`),
    ...range(TM).flatMap((i) => range(TN / 4).map((j) => `${acc(i, j)} = fma(vec4f(a${i >> 2}[${i & 3}]), b${j}, ${acc(i, j)});`)),
  ].join("\n      ");

  const storeVec = (v: string) => {
    if (epilogue === "swiglu") {
      return `let o = (P.yRow + row) * (P.N / 2u) + col / 2u; Y[o] = silu(${v}.x) * ${v}.y; Y[o + 1u] = silu(${v}.z) * ${v}.w;`;
    }
    const op = epilogue === "residual" ? "+=" : "=";
    return `let o = (P.yRow + row) * P.N + col; Y[o] ${op} ${v}.x; Y[o + 1u] ${op} ${v}.y; Y[o + 2u] ${op} ${v}.z; Y[o + 3u] ${op} ${v}.w;`;
  };
  const store = range(TM).map((i) => /* wgsl */ `
  { let row = m0 + lid.y * ${TM}u + ${i}u;
    if (row < P.M) {${range(TN / 4).map((j) => `
      { let col = n0 + lid.x * ${TN}u + ${j * 4}u; if (col < P.N) { ${storeVec(acc(i, j))} } }`).join("")}
    } }`).join("");

  return /* wgsl */ `
struct Params { M: u32, N: u32, K: u32, xRow: u32, yRow: u32, _a: u32, _b: u32, _c: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wq: array<u32>;
@group(0) @binding(2) var<storage, read> Ws: array<u32>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;
${scaleFn("Ws")}
fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

var<workgroup> xs: array<vec4f, ${(BK * BM) / 4}>;  // [k][m / 4]
var<workgroup> ws: array<vec4f, ${(BK * BN) / 4}>;  // [k][n / 4]

@compute @workgroup_size(${TX}, ${BM / TM})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(local_invocation_index) li: u32) {
  let n0 = wg.x * ${BN}u;
  let m0 = wg.y * ${BM}u;
  let wordsPerRow = P.K * ${bits}u / 32u;
  let groupsPerRow = P.K / ${GROUP}u;
  ${range(TM).map((i) => range(TN / 4).map((j) => `var ${acc(i, j)} = vec4f(0.0);`).join(" ")).join("\n  ")}
  for (var k0 = 0u; k0 < P.K; k0 += ${BK}u) {${xLoad}${wLoad}
    workgroupBarrier();
    for (var k = 0u; k < ${BK}u; k++) {
      ${inner}
    }
    workgroupBarrier();
  }${store}
}`;
}

/** Rotary embedding (rotate-half convention) on q and k heads of the fused qkv buffer, in place. */
export function ropeShader(headDim: number): string {
  const half = headDim / 2;
  return /* wgsl */ `
struct Params { tokens: u32, heads: u32, kvHeads: u32, stride: u32 }
@group(0) @binding(0) var<storage, read_write> QKV: array<f32>;
@group(0) @binding(1) var<storage, read> CS: array<f32>;      // cos [tokens, ${half}] then sin [tokens, ${half}]
@group(0) @binding(2) var<storage, read> qScale: array<f32>;  // per-token query scaling
@group(0) @binding(3) var<uniform> P: Params;
${FLAT_INDEX}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let gid = flatIndex(wg, nwg, li);
  let perToken = (P.heads + P.kvHeads) * ${half}u;
  if (gid >= P.tokens * perToken) { return; }
  let t = gid / perToken;
  let rem = gid % perToken;
  let head = rem / ${half}u;
  let i = rem % ${half}u;
  let base = t * P.stride + head * ${headDim}u;
  let x1 = QKV[base + i];
  let x2 = QKV[base + i + ${half}u];
  let c = CS[t * ${half}u + i];
  let s = CS[(P.tokens + t) * ${half}u + i];
  var o1 = x1 * c - x2 * s;
  var o2 = x2 * c + x1 * s;
  if (head < P.heads) {
    o1 *= qScale[t];
    o2 *= qScale[t];
  }
  QKV[base + i] = o1;
  QKV[base + i + ${half}u] = o2;
}`;
}

/**
 * Bidirectional attention with online softmax (flash-attention style).
 * A workgroup handles `rows` query tokens of one head and walks key tiles of 16.
 *
 * Each token has a tag `group << 16 | segment`. A query attends to a key of the same
 * group when the key is state (segment 0), shares the query's segment, or, in
 * state-sees-all mode, when the query is state. Each token also carries the key range
 * of its group, so workgroups skip key tiles outside it.
 */
export function attentionShader(headDim: number, rows: number): string {
  const threads = 128;
  const tk = 16;
  const tpr = threads / rows; // threads per query row
  const dpt = headDim / tpr; // output dims per thread
  if (!Number.isInteger(dpt) || (tk * headDim) % threads || (rows * tk) % threads) {
    throw new Error(`unsupported attention shape headDim=${headDim} rows=${rows}`);
  }
  const spt = (rows * tk) / threads; // scores per thread
  const lpt = (tk * headDim) / threads; // K/V loads per thread
  return /* wgsl */ `
struct Params { tokens: u32, heads: u32, kvHeads: u32, stateSeesAll: u32, scale: f32, stride: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read> tags: array<u32>;
@group(0) @binding(2) var<storage, read> ranges: array<u32>;  // [tokens][2]: key range of the token's group
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@group(0) @binding(4) var<uniform> P: Params;

const HD = ${headDim}u;
const R = ${rows}u;
const TK = ${tk}u;
const MASKED = -3.0e38;
var<workgroup> qs: array<f32, ${rows * headDim}>;
var<workgroup> kv: array<f32, ${tk * headDim}>;
var<workgroup> ps: array<f32, ${rows * tk}>;
var<workgroup> rowM: array<f32, ${rows}>;
var<workgroup> rowL: array<f32, ${rows}>;
var<workgroup> rowAlpha: array<f32, ${rows}>;
var<workgroup> keyStart: u32;
var<workgroup> keyEnd: u32;

fn allowed(qTag: u32, kTag: u32) -> bool {
  if ((qTag >> 16u) != (kTag >> 16u)) { return false; }
  let qSeg = qTag & 0xffffu;
  let kSeg = kTag & 0xffffu;
  return kSeg == 0u || qSeg == kSeg || (P.stateSeesAll == 1u && qSeg == 0u);
}

@compute @workgroup_size(${threads})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) t: u32) {
  let h = wg.y;
  let kvh = h / (P.heads / P.kvHeads);
  let q0 = wg.x * R;
  let r = t / ${tpr}u;
  let d0 = (t % ${tpr}u) * ${dpt}u;
  let qi = q0 + r;
  let qValid = qi < P.tokens;
  let kOffset = (P.heads + kvh) * HD;
  let vOffset = (P.heads + P.kvHeads + kvh) * HD;

  for (var d = 0u; d < ${dpt}u; d++) {
    var v = 0.0;
    if (qValid) { v = QKV[qi * P.stride + h * HD + d0 + d] * P.scale; }
    qs[r * HD + d0 + d] = v;
  }
  if (t < R) {
    rowM[t] = MASKED;
    rowL[t] = 0.0;
  }
  if (t == 0u) {
    var lo = 0xffffffffu;
    var hi = 0u;
    for (var i = 0u; i < R; i++) {
      if (q0 + i < P.tokens) {
        lo = min(lo, ranges[2u * (q0 + i)]);
        hi = max(hi, ranges[2u * (q0 + i) + 1u]);
      }
    }
    keyStart = (lo / TK) * TK;
    keyEnd = hi;
  }
  let kBegin = workgroupUniformLoad(&keyStart);
  let kEnd = workgroupUniformLoad(&keyEnd);

  var acc: array<f32, ${dpt}>;

  for (var kt = kBegin; kt < kEnd; kt += TK) {
    for (var i = 0u; i < ${lpt}u; i++) {
      let idx = t + i * ${threads}u;
      let key = kt + idx / HD;
      var v = 0.0;
      if (key < P.tokens) { v = QKV[key * P.stride + kOffset + idx % HD]; }
      kv[idx] = v;
    }
    workgroupBarrier();
    for (var i = 0u; i < ${spt}u; i++) {
      let e = t + i * ${threads}u;
      let er = e / TK;
      let ej = e % TK;
      let key = kt + ej;
      let query = q0 + er;
      var s = MASKED;
      if (key < P.tokens && query < P.tokens && allowed(tags[query], tags[key])) {
        var dot = 0.0;
        for (var d = 0u; d < HD; d++) { dot += qs[er * HD + d] * kv[ej * HD + d]; }
        s = dot;
      }
      ps[e] = s;
    }
    workgroupBarrier();
    if (t < R) {
      var mx = rowM[t];
      for (var j = 0u; j < TK; j++) { mx = max(mx, ps[t * TK + j]); }
      var sum = 0.0;
      for (var j = 0u; j < TK; j++) {
        let s = ps[t * TK + j];
        var p = 0.0;
        if (s > MASKED) { p = exp(s - mx); }
        ps[t * TK + j] = p;
        sum += p;
      }
      let alpha = exp(rowM[t] - mx);
      rowAlpha[t] = alpha;
      rowL[t] = rowL[t] * alpha + sum;
      rowM[t] = mx;
    }
    for (var i = 0u; i < ${lpt}u; i++) {
      let idx = t + i * ${threads}u;
      let key = kt + idx / HD;
      var v = 0.0;
      if (key < P.tokens) { v = QKV[key * P.stride + vOffset + idx % HD]; }
      kv[idx] = v;
    }
    workgroupBarrier();
    let alpha = rowAlpha[r];
    for (var d = 0u; d < ${dpt}u; d++) {
      var a = acc[d] * alpha;
      for (var j = 0u; j < TK; j++) { a += ps[r * TK + j] * kv[j * HD + d0 + d]; }
      acc[d] = a;
    }
    workgroupBarrier();
  }
  if (qValid) {
    let inv = 1.0 / rowL[r];
    for (var d = 0u; d < ${dpt}u; d++) {
      O[qi * (P.heads * HD) + h * HD + d0 + d] = acc[d] * inv;
    }
  }
}`;
}

/** Copy the readout rows of the hidden state into a compact buffer. */
export function gatherShader(): string {
  return /* wgsl */ `
struct Params { rows: u32, hidden: u32, _a: u32, _b: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> index: array<u32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
${FLAT_INDEX}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nwg: vec3u, @builtin(local_invocation_index) li: u32) {
  let gid = flatIndex(wg, nwg, li);
  if (gid >= P.rows * P.hidden) { return; }
  let r = gid / P.hidden;
  Y[gid] = X[index[r] * P.hidden + gid % P.hidden];
}`;
}

/** Label-token logits: L[r, j] = dot(X[r], H[j]) for the exported lm_head rows. */
export function headShader(): string {
  return /* wgsl */ `
struct Params { rows: u32, labels: u32, hidden: u32, _a: u32 }
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> H: array<f32>;
@group(0) @binding(2) var<storage, read_write> L: array<f32>;
@group(0) @binding(3) var<uniform> P: Params;
var<workgroup> partial: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let j = wg.x;
  let r = wg.y;
  var sum = 0.0;
  for (var i = li; i < P.hidden; i += 64u) { sum += X[r * P.hidden + i] * H[j * P.hidden + i]; }
  partial[li] = sum;
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride >>= 1u) {
    if (li < stride) { partial[li] += partial[li + stride]; }
    workgroupBarrier();
  }
  if (li == 0u) { L[r * P.labels + j] = partial[0]; }
}`;
}

