import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { Tokenizer } from "../src/tokenizer.ts";
import { PromptBuilder } from "../src/prompt.ts";
import { validateManifest } from "../src/manifest.ts";
import type { DecisionRequest } from "../src/types.ts";

const EXPORT = process.env.NEMOTRON_EXPORT ?? "models/nemotron-8b-q3";
const GOLDEN = process.env.NEMOTRON_GOLDEN ?? "test/fixtures/generated/nemotron-8b-q3-dequant.golden.json";
const ready = existsSync(`${EXPORT}/manifest.json`) && existsSync(GOLDEN);

test("prepared reads match the Python reference token for token", { skip: !ready && "run `make fixtures` first" }, () => {
  const manifest = validateManifest(JSON.parse(readFileSync(`${EXPORT}/manifest.json`, "utf8")));
  const tokenizer = new Tokenizer(JSON.parse(readFileSync(`${EXPORT}/tokenizer.json`, "utf8")));
  const builder = new PromptBuilder(tokenizer, manifest);
  const requests: DecisionRequest[] = JSON.parse(readFileSync("test/requests.json", "utf8"));
  const golden = JSON.parse(readFileSync(GOLDEN, "utf8"));
  for (const c of golden.cases) {
    const reads = builder.prepare(requests[c.request_index], c.layout);
    assert.equal(reads.length, c.reads.length, `read count for request ${c.request_index} ${c.layout}`);
    reads.forEach((read, i) => {
      const ref = c.reads[i];
      const where = `request ${c.request_index} ${c.layout} read ${i}`;
      assert.deepEqual(read.inputIds, ref.input_ids, `${where}: input ids`);
      assert.deepEqual(read.positionIds, ref.position_ids, `${where}: positions`);
      assert.deepEqual(read.marks, ref.marks, `${where}: marks`);
      assert.deepEqual(read.candidateIds, ref.candidate_ids, `${where}: candidates`);
      assert.deepEqual(read.questionTypeIds, ref.question_type_ids, `${where}: question types`);
    });
  }
});

test("label tokens encode to the exported label token ids", { skip: !ready && "run `make fixtures` first" }, () => {
  const manifest = validateManifest(JSON.parse(readFileSync(`${EXPORT}/manifest.json`, "utf8")));
  const tokenizer = new Tokenizer(JSON.parse(readFileSync(`${EXPORT}/tokenizer.json`, "utf8")));
  for (const kind of ["noul", "choice", "score"] as const) {
    const ids = manifest.decision.labels[kind].map((label) => tokenizer.encode(label));
    assert.deepEqual(ids.map((t) => t.length), ids.map(() => 1));
    assert.deepEqual(ids.map((t) => t[0]), manifest.decision.labelTokenIds[kind]);
  }
});
