import { answer, softmax } from "./answers.ts";
import { DecisionRuntime, type ForwardBatch, type RuntimeOptions } from "./gpu/runtime.ts";
import { validateManifest, type Manifest } from "./manifest.ts";
import { PromptBuilder } from "./prompt.ts";
import { urlSource, type ModelSource, type UrlSourceOptions } from "./source.ts";
import { Tokenizer } from "./tokenizer.ts";
import type {
  Answer,
  DecisionAttentionLayout,
  DecisionRequest,
  DecisionResult,
  PreparedRead,
} from "./types.ts";

export interface LoadOptions extends RuntimeOptions, UrlSourceOptions {}

export interface DecideOptions {
  /** Attention layout; defaults to the checkpoint's (`state_sees_own_question`). */
  layout?: DecisionAttentionLayout;
  /**
   * Token budget per forward pass. Independent reads (one per question in the default
   * layout) are packed into one pass up to this many tokens. Default 2048.
   */
  maxBatchTokens?: number;
}

/** Raw (untempered) option logits of every question of one read. */
export type ReadScores = Float32Array[];

export class NemotronDecision {
  readonly manifest: Manifest;
  readonly tokenizer: Tokenizer;
  readonly prompts: PromptBuilder;
  readonly runtime: DecisionRuntime;
  private readonly headIndex: Map<number, number>;

  private constructor(manifest: Manifest, tokenizer: Tokenizer, runtime: DecisionRuntime) {
    this.manifest = manifest;
    this.tokenizer = tokenizer;
    this.runtime = runtime;
    this.prompts = new PromptBuilder(tokenizer, manifest);
    this.headIndex = new Map(manifest.head.tokenIds.map((id, i) => [id, i]));
  }

  /**
   * Load an exported model from a URL prefix (the directory holding `manifest.json`)
   * or a custom `ModelSource`.
   */
  static async load(source: string | URL | ModelSource, options: LoadOptions = {}): Promise<NemotronDecision> {
    const src = typeof source === "string" || source instanceof URL ? urlSource(source, options) : source;
    const manifest = validateManifest(JSON.parse(await src.readText("manifest.json")));
    const tokenizer = new Tokenizer(JSON.parse(await src.readText("tokenizer.json")));
    const runtime = await DecisionRuntime.create(manifest, (name) => src.readBinary(name), options);
    return new NemotronDecision(manifest, tokenizer, runtime);
  }

  /** Validate and tokenize a request into model reads, without running the model. */
  prepare(request: DecisionRequest, layout?: DecisionAttentionLayout): PreparedRead[] {
    return this.prompts.prepare(request, layout);
  }

  /** Answer the named questions of a request (the System One API). */
  async decide(request: DecisionRequest, options: DecideOptions = {}): Promise<DecisionResult> {
    const reads = this.prepare(request, options.layout);
    const scores = await this.score(reads, options.maxBatchTokens);
    const temperature = this.manifest.decision.temperature;
    const answers: Record<string, Answer> = {};
    reads.forEach((read, r) => {
      read.questions.forEach((q, i) => {
        answers[q.name] = answer(q, softmax(scores[r][i], temperature[q.type] ?? 1));
      });
    });
    const inputTokens = reads.reduce((n, read) => n + read.inputIds.length, 0);
    return { answers, usage: { input_tokens: inputTokens, output_tokens: 0 } };
  }

  /** Alias of `decide` named after the checkpoint's `system_one` method. */
  systemOne(request: DecisionRequest, options?: DecideOptions): Promise<DecisionResult> {
    return this.decide(request, options);
  }

  /** Raw option logits for prepared reads, packing reads into batched forward passes. */
  async score(reads: PreparedRead[], maxBatchTokens = 2048): Promise<ReadScores[]> {
    const results: ReadScores[] = new Array(reads.length);
    let batch: number[] = [];
    let tokens = 0;
    const flush = async () => {
      if (!batch.length) return;
      const indices = batch;
      batch = [];
      tokens = 0;
      const scores = await this.forwardReads(indices.map((i) => reads[i]));
      indices.forEach((readIndex, j) => (results[readIndex] = scores[j]));
    };
    for (let i = 0; i < reads.length; i++) {
      const n = reads[i].inputIds.length;
      const sameLayout = !batch.length || reads[batch[0]].layout === reads[i].layout;
      if (batch.length && (tokens + n > maxBatchTokens || !sameLayout)) await flush();
      batch.push(i);
      tokens += n;
    }
    await flush();
    return results;
  }

  private async forwardReads(reads: PreparedRead[]): Promise<ReadScores[]> {
    const total = reads.reduce((n, r) => n + r.inputIds.length, 0);
    const inputIds = new Uint32Array(total);
    const positionIds = new Uint32Array(total);
    const tags = new Uint32Array(total);
    const groupRanges = new Uint32Array(2 * total);
    const readoutRows: number[] = [];
    let offset = 0;
    reads.forEach((read, group) => {
      const n = read.inputIds.length;
      inputIds.set(read.inputIds, offset);
      positionIds.set(read.positionIds, offset);
      // Segment 0 is state; question k of a packed read is segment k + 1.
      let segment = 0;
      let start = read.stateLength ?? n;
      let markIndex = 0;
      for (let t = 0; t < n; t++) {
        if (read.stateLength != null && t >= start) {
          segment = markIndex + 1;
          if (t + 1 === read.marks[markIndex]) {
            start = read.marks[markIndex];
            markIndex++;
          }
        }
        tags[offset + t] = (group << 16) | segment;
        groupRanges[2 * (offset + t)] = offset;
        groupRanges[2 * (offset + t) + 1] = offset + n;
      }
      for (const mark of read.marks) readoutRows.push(offset + mark - 1);
      offset += n;
    });
    if (reads.length > 0xffff) throw new Error("too many reads in one batch");
    const batch: ForwardBatch = {
      inputIds,
      positionIds,
      tags,
      groupRanges,
      readoutRows,
      stateSeesAll: reads[0].layout === "state_sees_all_questions",
    };
    const logits = await this.runtime.forward(batch);
    const nHead = this.manifest.head.tokenIds.length;
    let row = 0;
    return reads.map((read) =>
      read.candidateIds.map((candidates) => {
        const base = row++ * nHead;
        return Float32Array.from(candidates, (id) => {
          const index = this.headIndex.get(id);
          if (index === undefined) throw new Error(`token ${id} has no exported lm_head row`);
          return logits[base + index];
        });
      }),
    );
  }

  dispose(): void {
    this.runtime.destroy();
  }
}
