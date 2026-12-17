/**
 * Request validation and prompt preparation, ported from the checkpoint's
 * `decision_utils.prepare_decisions` and Transformers'
 * `apply_chat_template(..., sanitize_control_tokens=True)`.
 */

import type { Manifest } from "./manifest.ts";
import { pyJsonDumps } from "./pyjson.ts";
import type { Tokenizer } from "./tokenizer.ts";
import {
  QUESTION_TYPES,
  type DecisionAttentionLayout,
  type DecisionRequest,
  type PreparedQuestion,
  type PreparedRead,
} from "./types.ts";

// transformers.utils.chat_template_utils._CONTROL_TOKEN_START / _END
const MARK_START = "\u{F0000}";
const MARK_END = "\u{F0001}";
const LAYOUTS: DecisionAttentionLayout[] = [
  "state_sees_own_question",
  "state_sees_no_questions",
  "state_sees_all_questions",
];

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function alternation(tokens: string[]): string {
  const sorted = [...tokens].sort((a, b) => b.length - a.length);
  return sorted.length ? sorted.map(escapeRegex).join("|") : "(?!)";
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Python's json.dumps rejects NaN and Infinity anywhere in the request. */
function assertJsonCompliant(value: unknown): void {
  if (typeof value === "number" && !Number.isFinite(value)) {
    throw new Error(`Out of range float values are not JSON compliant: ${value}`);
  }
  if (Array.isArray(value)) value.forEach(assertJsonCompliant);
  else if (isPlainObject(value)) Object.values(value).forEach(assertJsonCompliant);
}

export class PromptBuilder {
  private readonly controlRe: RegExp;
  private readonly markersRe: RegExp;
  private readonly newlineIds: number[];
  private readonly tokenizer: Tokenizer;
  private readonly manifest: Manifest;

  constructor(tokenizer: Tokenizer, manifest: Manifest) {
    this.tokenizer = tokenizer;
    this.manifest = manifest;
    const chatControl = new Set(manifest.prompt.chatControlTokens ?? []);
    const added = [...tokenizer.addedTokens.values()];
    // Tokenizer._get_control_tokens with chat_control_tokens set: special added tokens
    // plus the listed chat control tokens.
    const control = added.filter((t) => t.special || chatControl.has(t.content)).map((t) => t.content);
    if (!manifest.prompt.chatControlTokens) {
      // Without the list, Transformers also counts added tokens written in the template.
      const templateText = manifest.prompt.prefix + manifest.prompt.suffix;
      for (const t of added) {
        if (!t.special && templateText.includes(t.content) && t.content.trim()) control.push(t.content);
      }
    }
    this.controlRe = new RegExp(alternation(control), "gu");
    this.markersRe = new RegExp(
      `${MARK_START}(${alternation(added.map((t) => t.content))})${MARK_END}|[${MARK_START}${MARK_END}]`,
      "u",
    );
    this.newlineIds = tokenizer.encode("\n");
  }

  /** Validate the request and build each question's options, as `decision_utils._questions`. */
  questions(request: DecisionRequest): PreparedQuestion[] {
    const config = this.manifest.decision;
    if (!isPlainObject(request) || !("state" in request)) {
      throw new Error("A decision request must contain state and questions");
    }
    const unknown = Object.keys(request).filter((k) => !["state", "questions", "assets"].includes(k));
    if (unknown.length) {
      throw new Error(`Unsupported request fields: ${unknown.sort().join(", ")}; this checkpoint accepts text decisions`);
    }
    if ("assets" in request && (!isPlainObject(request.assets) || Object.keys(request.assets).length)) {
      throw new Error("assets must be an empty object; this checkpoint accepts text decisions");
    }
    const questions = request.questions;
    const count = isPlainObject(questions) ? Object.keys(questions).length : 0;
    if (!isPlainObject(questions) || count < 1 || count > config.maxQuestions) {
      throw new Error(`questions must contain 1-${config.maxQuestions} named questions`);
    }
    assertJsonCompliant(request);
    const result: PreparedQuestion[] = [];
    for (const [name, question] of Object.entries(questions)) {
      if (!name || !isPlainObject(question)) {
        throw new Error("Each question needs a nonempty string name and an object value");
      }
      const kind = question.type;
      if (!QUESTION_TYPES.includes(kind) || !("instructions" in question)) {
        throw new Error(`${name}: type must be choice, noul, or score, and instructions is required`);
      }
      if (Object.keys(question).some((k) => !["type", "instructions", "criteria"].includes(k))) {
        throw new Error(`${name}: unsupported question fields`);
      }
      const criteria = (question as { criteria?: unknown }).criteria;
      let options: string[];
      let descriptions: unknown[];
      if (kind === "noul") {
        if (criteria != null && (!isPlainObject(criteria) || Object.keys(criteria).some((k) => k !== "false" && k !== "true"))) {
          throw new Error(`${name}: boolean criteria may only contain false and true`);
        }
        const c = (criteria ?? {}) as Record<string, unknown>;
        options = [...config.noulOptions];
        descriptions = [
          "false" in c ? c.false : "No, the condition does not hold.",
          "true" in c ? c.true : "Yes, the condition holds.",
        ];
      } else if (kind === "choice") {
        if (!isPlainObject(criteria) || Object.keys(criteria).length < 2 || Object.keys(criteria).some((k) => !k)) {
          throw new Error(`${name}: criteria must contain at least two named choices`);
        }
        options = Object.keys(criteria);
        descriptions = Object.values(criteria);
      } else {
        if (!Array.isArray(criteria) || criteria.length < 2) {
          throw new Error(`${name}: criteria must contain at least two ordered levels`);
        }
        options = criteria.map((_, i) => String(i));
        descriptions = [...criteria];
      }
      const labels = config.labels[kind];
      if (options.length > labels.length) {
        throw new Error(`${name}: at most ${labels.length} options are supported`);
      }
      result.push({
        name,
        type: kind,
        instructions: question.instructions,
        options,
        descriptions,
        labels: labels.slice(0, options.length),
      });
    }
    return result;
  }

  /** `tokenizer.apply_chat_template` of `decision_template.jinja` with sanitized control tokens. */
  render(content: string, part: "full" | "state" | "question"): number[] {
    const { prefix, suffix } = this.manifest.prompt;
    // mark_control_tokens: drop forged markers, then wrap control tokens in markers.
    const marked = content
      .replaceAll(MARK_START, "")
      .replaceAll(MARK_END, "")
      .replace(this.controlRe, (token) => `${MARK_START}${token}${MARK_END}`);
    const rendered = (part !== "question" ? prefix : "") + marked + (part !== "state" ? suffix : "");
    return this.encodeMarked(rendered);
  }

  /** transformers.utils.chat_template_utils.encode_marked_chat */
  private encodeMarked(chat: string): number[] {
    // split() with one capture group gives [text, token, text, token, ..., text], with
    // undefined in place of the token for a lone marker.
    const pieces = chat.split(this.markersRe);
    const ids = this.tokenizer.encode(pieces[0]);
    for (let i = 1; i < pieces.length; i++) {
      const piece = pieces[i];
      if (!piece) continue;
      const asText = i % 2 === 1;
      const pieceIds = this.encodePiece(piece, asText);
      if (asText && pieceIds.includes(this.tokenizer.tokenToId(piece) ?? -1)) {
        throw new Error(`Can't sanitize ${JSON.stringify(piece)}: the tokenizer produces it from plain text`);
      }
      ids.push(...pieceIds);
    }
    return ids;
  }

  private encodePiece(piece: string, asText: boolean): number[] {
    const options = { addedTokens: !asText };
    // Encode after a newline and strip it again, as Transformers does.
    const withNewline = this.tokenizer.encode("\n" + piece, options);
    const n = this.newlineIds.length;
    if (this.newlineIds.every((id, i) => withNewline[i] === id)) return withNewline.slice(n);
    return this.tokenizer.encode(piece, options);
  }

  /** Port of `prepare_decisions`: the model reads for one request. */
  prepare(request: DecisionRequest, layout?: DecisionAttentionLayout): PreparedRead[] {
    const config = this.manifest.decision;
    layout ??= config.decisionAttentionLayout;
    if (!LAYOUTS.includes(layout)) {
      throw new Error(`decision_attention_layout must be one of ${LAYOUTS.join(", ")}`);
    }
    const questions = this.questions(request);
    const shared = layout !== "state_sees_own_question";
    const readout = config.readoutTokenId;
    const separator = config.stateEndTokenId;
    let stateIds: number[] = [];
    if (separator != null) {
      // Close the state value but leave the outer JSON object open.
      const state = pyJsonDumps({ state: request.state }).slice(0, -1);
      stateIds = this.render(state, "state");
      if (stateIds.includes(separator) || stateIds.includes(readout)) {
        throw new Error("The rendered state already contains a reserved mask or state_end_token_id");
      }
      stateIds.push(separator);
    } else if (shared) {
      throw new Error(`${layout} requires state_end_token_id in the decision config`);
    }

    const limit = Math.min(config.maxInputTokens, this.manifest.model.maxPositionEmbeddings);
    const prompts: number[][] = [];
    const candidates: number[][] = [];
    for (const q of questions) {
      const options = q.labels.map((code, i) => ({ code, label: q.options[i], meaning: q.descriptions[i] }));
      const fields = { question: q.instructions, options };
      let ids: number[];
      if (separator == null) {
        ids = this.render(pyJsonDumps({ state: request.state, ...fields }), "full");
      } else {
        ids = this.render(", " + pyJsonDumps(fields).slice(1), "question");
        if (ids.includes(separator)) throw new Error("The state separator must occur exactly once in the rendered prompt");
      }
      if (!ids.length || ids[ids.length - 1] !== readout || ids.indexOf(readout) !== ids.length - 1) {
        throw new Error("The decision template must produce exactly one trailing trained mask");
      }
      const length = stateIds.length + ids.length;
      if (length > limit) {
        throw new Error(`${q.name}: ${length} tokens exceed max_input_tokens=${limit}; input is not truncated`);
      }
      prompts.push(ids);
      candidates.push(config.labelTokenIds[q.type].slice(0, q.options.length));
    }
    const typeIds = questions.map((q) => QUESTION_TYPES.indexOf(q.type));

    if (shared) {
      const stateLength = stateIds.length;
      const inputIds = [...stateIds];
      const positionIds = Array.from({ length: stateLength }, (_, i) => i);
      const marks: number[] = [];
      for (const suffix of prompts) {
        inputIds.push(...suffix);
        for (let i = 0; i < suffix.length; i++) positionIds.push(stateLength + i);
        marks.push(inputIds.length);
      }
      const totalCandidates = candidates.reduce((n, c) => n + c.length, 0);
      if (inputIds.length > limit || totalCandidates > config.maxCandidatesPerRead) {
        throw new Error(`${layout} request exceeds the read limit`);
      }
      return [{ inputIds, positionIds, marks, candidateIds: candidates, questionTypeIds: typeIds, questions, layout, stateLength }];
    }
    return questions.map((q, i) => {
      const inputIds = [...stateIds, ...prompts[i]];
      return {
        inputIds,
        positionIds: inputIds.map((_, p) => p),
        marks: [inputIds.length],
        candidateIds: [candidates[i]],
        questionTypeIds: [typeIds[i]],
        questions: [q],
        layout,
        stateLength: null,
      };
    });
  }
}
