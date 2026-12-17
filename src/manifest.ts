import type { DecisionAttentionLayout, QuestionType } from "./types.ts";

export const FORMAT = "nemotron-decision-webgpu";
export const FORMAT_VERSION = 1;

export interface TensorEntry {
  file: string;
  offset: number;
  byteLength: number;
  dtype: "f32" | "f16" | "q3" | "q4" | "q8";
  shape: number[];
}

/** `manifest.json` written by `python/nemotron_webgpu/export.py`. */
export interface Manifest {
  format: typeof FORMAT;
  version: number;
  source: Record<string, unknown>;
  model: {
    hiddenSize: number;
    intermediateSize: number;
    numLayers: number;
    numHeads: number;
    numKvHeads: number;
    headDim: number;
    vocabSize: number;
    rmsNormEps: number;
    maxPositionEmbeddings: number;
  };
  rope: {
    type: string;
    invFreq: number[];
    attentionScaling: number;
    llama4ScalingBeta: number;
    originalMaxPositionEmbeddings: number;
  };
  quantization: {
    /** Default bits of the decoder-layer weights; `tensorBits` and each tensor's dtype are authoritative. */
    bits: 3 | 4 | 8;
    embedBits: 4 | 8;
    groupSize: number;
    tensorBits?: Partial<Record<"qkv" | "o" | "gate_up" | "down", 3 | 4 | 8>>;
    gptq?: { tensors: string[]; calibrationTokens: number } | null;
  };
  embedding: { chunks: { start: number; rows: number; tensor: string }[] };
  head: { tokenIds: number[]; tensor: string };
  decision: {
    labels: Record<QuestionType, string[]>;
    labelTokenIds: Record<QuestionType, number[]>;
    temperature: Partial<Record<QuestionType, number>>;
    noulOptions: string[];
    maxCandidatesPerRead: number;
    maxQuestions: number;
    maxInputTokens: number;
    readoutTokenId: number;
    stateEndTokenId: number | null;
    decisionAttentionLayout: DecisionAttentionLayout;
  };
  prompt: { prefix: string; suffix: string; chatControlTokens: string[] | null };
  files: { name: string; byteLength: number; sha256: string }[];
  tensors: Record<string, TensorEntry>;
}

export function validateManifest(value: unknown): Manifest {
  const manifest = value as Manifest;
  if (manifest?.format !== FORMAT) throw new Error("not a nemotron-decision-webgpu manifest");
  if (manifest.version !== FORMAT_VERSION) {
    throw new Error(`unsupported manifest version ${manifest.version}; expected ${FORMAT_VERSION}`);
  }
  if (manifest.quantization.groupSize !== 32) throw new Error("only group size 32 is supported");
  for (const [name, entry] of Object.entries(manifest.tensors)) {
    if (!["f32", "f16", "q3", "q4", "q8"].includes(entry.dtype)) throw new Error(`${name}: unsupported dtype ${entry.dtype}`);
    if (entry.dtype === "q3" && name.startsWith("embed.")) throw new Error(`${name}: int3 embeddings are not supported`);
  }
  return manifest;
}
