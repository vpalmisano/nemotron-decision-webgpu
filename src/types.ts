export type QuestionType = "noul" | "choice" | "score";

/** Question types in `transformers.decision.Question.questions_types` order. */
export const QUESTION_TYPES: readonly QuestionType[] = ["noul", "choice", "score"];

export type DecisionAttentionLayout =
  | "state_sees_own_question"
  | "state_sees_no_questions"
  | "state_sees_all_questions";

export interface NoulQuestionSpec {
  type: "noul";
  instructions: unknown;
  criteria?: { true?: unknown; false?: unknown } | null;
}

export interface ChoiceQuestionSpec {
  type: "choice";
  instructions: unknown;
  /** Option name -> description. At least two options. */
  criteria: Record<string, unknown>;
}

export interface ScoreQuestionSpec {
  type: "score";
  instructions: unknown;
  /** Ordered level descriptions, lowest first. At least two levels. */
  criteria: unknown[];
}

export type QuestionSpec = NoulQuestionSpec | ChoiceQuestionSpec | ScoreQuestionSpec;

/** A System One text request: evidence in `state`, named questions about it. */
export interface DecisionRequest {
  state: unknown;
  questions: Record<string, QuestionSpec>;
  /** Accepted only as an empty object, for compatibility with the HTTP schema. */
  assets?: Record<string, never>;
}

export interface NoulAnswer {
  type: "noul";
  /** Probability that the condition holds. */
  noul: number;
}

export interface ChoiceAnswer {
  type: "choice";
  choice: string;
  confidence: number;
  probabilities: Record<string, number>;
}

export interface ScoreAnswer {
  type: "score";
  /** Expected zero-based level index. */
  score: number;
  legend: Record<string, unknown>;
  confidence: number;
  probabilities: Record<string, number>;
}

export type Answer = NoulAnswer | ChoiceAnswer | ScoreAnswer;

export interface DecisionResult {
  answers: Record<string, Answer>;
  usage: { input_tokens: number; output_tokens: 0 };
}

/** A validated question in template order, as the checkpoint's `decision_utils` builds it. */
export interface PreparedQuestion {
  name: string;
  type: QuestionType;
  instructions: unknown;
  options: string[];
  descriptions: unknown[];
  labels: string[];
}

/** One model read: the inputs of a single forward pass. */
export interface PreparedRead {
  inputIds: number[];
  positionIds: number[];
  /** Token count through each readout token; the model reads position `mark - 1`. */
  marks: number[];
  candidateIds: number[][];
  questionTypeIds: number[];
  questions: PreparedQuestion[];
  layout: DecisionAttentionLayout;
  /** Tokens of the shared state (packed layouts only). */
  stateLength: number | null;
}
