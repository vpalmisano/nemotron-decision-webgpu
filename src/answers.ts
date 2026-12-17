import type { Answer, PreparedQuestion } from "./types.ts";

export function softmax(scores: ArrayLike<number>, temperature = 1): number[] {
  const scaled = Array.from(scores, (s) => s / temperature);
  const max = Math.max(...scaled);
  const exps = scaled.map((s) => Math.exp(s - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

/** `transformers.decision.Question.answer`: the System One answer from option probabilities. */
export function answer(question: PreparedQuestion, probabilities: number[]): Answer {
  const n = probabilities.length;
  const byOption: Record<string, number> = {};
  question.options.forEach((option, i) => (byOption[option] = probabilities[i]));
  if (question.type === "noul") return { type: "noul", noul: byOption["true"] };

  // max() keeps the first of equal maxima, in option order.
  let best = question.options[0];
  for (const option of question.options) if (byOption[option] > byOption[best]) best = option;
  if (question.type === "choice") {
    const confidence = n === 1 ? 1 : Math.max(0, (byOption[best] - 1 / n) / (1 - 1 / n));
    return { type: "choice", choice: best, confidence, probabilities: byOption };
  }
  const bestLevel = Number(best);
  const distance = probabilities.reduce((sum, p, level) => sum + p * Math.abs(level - bestLevel), 0);
  let uniform = 0;
  for (let level = 0; level < n; level++) uniform += Math.abs(level - (n - 1) / 2);
  uniform /= n;
  const confidence = n === 1 ? 1 : Math.max(0, 1 - distance / uniform);
  const score = probabilities.reduce((sum, p, level) => sum + level * p, 0);
  const legend: Record<string, unknown> = {};
  question.options.forEach((option, i) => (legend[option] = question.descriptions[i]));
  return { type: "score", score, legend, confidence, probabilities: byOption };
}
