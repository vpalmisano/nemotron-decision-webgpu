/**
 * Byte-level BPE tokenizer for Hugging Face `tokenizer.json` files of the shape the
 * Nemotron Decision checkpoint uses: no normalizer, a `Split` regex pre-tokenizer
 * followed by `ByteLevel`, and a `BPE` model (optionally with `ignore_merges`).
 *
 * It reproduces `tokenizers` encoding, including added-token matching (leftmost-longest,
 * on raw text) and `split_special_tokens` (`addedTokens: false`).
 */

export interface AddedTokenJSON {
  id: number;
  content: string;
  special: boolean;
  lstrip?: boolean;
  rstrip?: boolean;
  normalized?: boolean;
  single_word?: boolean;
}

interface PreTokenizerJSON {
  type: string;
  pretokenizers?: PreTokenizerJSON[];
  pattern?: { Regex?: string; String?: string };
  behavior?: string;
  invert?: boolean;
  add_prefix_space?: boolean;
  use_regex?: boolean;
}

export interface TokenizerJSON {
  added_tokens: AddedTokenJSON[];
  normalizer: unknown;
  pre_tokenizer: PreTokenizerJSON;
  model: {
    type: string;
    vocab: Record<string, number>;
    merges: (string | [string, string])[];
    ignore_merges?: boolean;
    byte_fallback?: boolean;
    unk_token?: string | null;
    continuing_subword_prefix?: string | null;
    end_of_word_suffix?: string | null;
  };
}

export interface EncodeOptions {
  /**
   * Which added tokens to match in the text:
   * - `true` (default): all of them, like `tokenizer.encode(text)`.
   * - `"nonSpecial"`: only non-special ones, like `split_special_tokens=True`.
   * - `false`: none; the whole text is plain text, like Transformers'
   *   `_encode_without_added_tokens` (used for sanitized chat-template input).
   */
  addedTokens?: boolean | "nonSpecial";
}

/** GPT-2 byte-to-unicode table used by the ByteLevel pre-tokenizer. */
function byteToUnicode(): string[] {
  const table: string[] = new Array(256);
  const printable: number[] = [];
  for (let b = 33; b <= 126; b++) printable.push(b);
  for (let b = 161; b <= 172; b++) printable.push(b);
  for (let b = 174; b <= 255; b++) printable.push(b);
  const set = new Set(printable);
  let extra = 0;
  for (let b = 0; b < 256; b++) {
    table[b] = String.fromCodePoint(set.has(b) ? b : 256 + extra++);
  }
  return table;
}

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class Tokenizer {
  readonly vocab: Map<string, number>;
  readonly idToToken: string[];
  readonly addedTokens: Map<string, AddedTokenJSON>;
  private readonly addedRe: RegExp | null;
  private readonly nonSpecialRe: RegExp | null;
  private readonly splitRe: RegExp;
  private readonly mergeRanks: Map<string, number>;
  private readonly ignoreMerges: boolean;
  private readonly bytes = byteToUnicode();
  private readonly encoder = new TextEncoder();
  private readonly cache = new Map<string, number[]>();

  constructor(json: TokenizerJSON) {
    const model = json.model;
    if (model.type !== "BPE") throw new Error(`unsupported tokenizer model ${model.type}`);
    if (json.normalizer) throw new Error("tokenizers with a normalizer are not supported");
    if (model.byte_fallback || model.continuing_subword_prefix || model.end_of_word_suffix) {
      throw new Error("unsupported BPE options");
    }
    this.splitRe = Tokenizer.parsePreTokenizer(json.pre_tokenizer);
    this.vocab = new Map(Object.entries(model.vocab));
    this.idToToken = [];
    for (const [token, id] of this.vocab) this.idToToken[id] = token;
    this.mergeRanks = new Map();
    model.merges.forEach((merge, rank) => {
      const key = typeof merge === "string" ? merge : `${merge[0]} ${merge[1]}`;
      if (!this.mergeRanks.has(key)) this.mergeRanks.set(key, rank);
    });
    this.ignoreMerges = model.ignore_merges ?? false;
    this.addedTokens = new Map();
    for (const token of json.added_tokens) {
      if (token.lstrip || token.rstrip || token.single_word || token.normalized) {
        throw new Error(`unsupported added token options for ${token.content}`);
      }
      this.addedTokens.set(token.content, token);
      this.idToToken[token.id] = token.content;
    }
    // Longest first: JS alternation takes the first alternative that matches, which
    // then equals the leftmost-longest match the Rust tokenizer uses.
    const alternation = (tokens: string[]) => {
      const sorted = [...tokens].sort((a, b) => b.length - a.length);
      return sorted.length ? new RegExp(sorted.map(escapeRegex).join("|"), "gu") : null;
    };
    this.addedRe = alternation([...this.addedTokens.keys()]);
    this.nonSpecialRe = alternation(json.added_tokens.filter((t) => !t.special).map((t) => t.content));
  }

  static async fromUrl(url: string | URL, init?: RequestInit): Promise<Tokenizer> {
    const response = await fetch(url, init);
    if (!response.ok) throw new Error(`failed to fetch tokenizer: ${response.status}`);
    return new Tokenizer(await response.json());
  }

  private static parsePreTokenizer(pre: PreTokenizerJSON): RegExp {
    const steps = pre.type === "Sequence" ? pre.pretokenizers ?? [] : [pre];
    const [split, byteLevel] = steps;
    if (
      steps.length !== 2 ||
      split.type !== "Split" ||
      split.behavior !== "Isolated" ||
      split.invert ||
      !split.pattern?.Regex ||
      byteLevel.type !== "ByteLevel" ||
      byteLevel.use_regex ||
      byteLevel.add_prefix_space
    ) {
      throw new Error("unsupported pre-tokenizer: expected Sequence[Split(Isolated), ByteLevel]");
    }
    return new RegExp(split.pattern.Regex, "gu");
  }

  tokenToId(token: string): number | undefined {
    return this.addedTokens.get(token)?.id ?? this.vocab.get(token);
  }

  /** Encode text without adding BOS/EOS (`add_special_tokens=False`). */
  encode(text: string, options: EncodeOptions = {}): number[] {
    const ids: number[] = [];
    const mode = options.addedTokens ?? true;
    const re = mode === false ? null : mode === "nonSpecial" ? this.nonSpecialRe : this.addedRe;
    if (!re) {
      this.encodeText(text, ids);
      return ids;
    }
    let last = 0;
    for (const match of text.matchAll(re)) {
      if (match.index > last) this.encodeText(text.slice(last, match.index), ids);
      ids.push(this.addedTokens.get(match[0])!.id);
      last = match.index + match[0].length;
    }
    if (last < text.length) this.encodeText(text.slice(last), ids);
    return ids;
  }

  decode(ids: number[]): string {
    const unicodeToByte = new Map(this.bytes.map((ch, b) => [ch, b]));
    const out: number[] = [];
    const decoder = new TextDecoder();
    let text = "";
    for (const id of ids) {
      const token = this.idToToken[id];
      if (token === undefined) continue;
      if (this.addedTokens.has(token)) {
        text += decoder.decode(new Uint8Array(out.splice(0))) + token;
        continue;
      }
      for (const ch of token) out.push(unicodeToByte.get(ch) ?? 63);
    }
    return text + decoder.decode(new Uint8Array(out));
  }

  private encodeText(text: string, ids: number[]): void {
    let last = 0;
    for (const match of text.matchAll(this.splitRe)) {
      if (match[0].length === 0) continue;
      if (match.index > last) this.encodeWord(text.slice(last, match.index), ids);
      this.encodeWord(match[0], ids);
      last = match.index + match[0].length;
    }
    if (last < text.length) this.encodeWord(text.slice(last), ids);
  }

  private encodeWord(word: string, ids: number[]): void {
    const cached = this.cache.get(word);
    if (cached) {
      ids.push(...cached);
      return;
    }
    let mapped = "";
    for (const b of this.encoder.encode(word)) mapped += this.bytes[b];
    const result = this.bpe(mapped);
    if (this.cache.size > 50_000) this.cache.clear();
    this.cache.set(word, result);
    ids.push(...result);
  }

  private bpe(word: string): number[] {
    if (this.ignoreMerges) {
      const direct = this.vocab.get(word);
      if (direct !== undefined) return [direct];
    }
    let symbols = Array.from(word);
    while (symbols.length > 1) {
      let bestRank = Infinity;
      let bestIndex = -1;
      for (let i = 0; i < symbols.length - 1; i++) {
        const rank = this.mergeRanks.get(`${symbols[i]} ${symbols[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIndex = i;
        }
      }
      if (bestIndex < 0) break;
      const first = symbols[bestIndex];
      const second = symbols[bestIndex + 1];
      const merged: string[] = [];
      for (let i = 0; i < symbols.length; i++) {
        if (i < symbols.length - 1 && symbols[i] === first && symbols[i + 1] === second) {
          merged.push(first + second);
          i++;
        } else {
          merged.push(symbols[i]);
        }
      }
      symbols = merged;
    }
    return symbols.map((symbol) => {
      const id = this.vocab.get(symbol);
      if (id === undefined) throw new Error(`token ${JSON.stringify(symbol)} is not in the vocabulary`);
      return id;
    });
  }
}
