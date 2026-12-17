import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { Tokenizer } from "../src/tokenizer.ts";
import { pyJsonDumps } from "../src/pyjson.ts";

const FIXTURE = "test/fixtures/generated/tokenizer.json";
const TOKENIZER = process.env.NEMOTRON_EXPORT ? `${process.env.NEMOTRON_EXPORT}/tokenizer.json` : "models/nemotron-8b-q3/tokenizer.json";
const ready = existsSync(FIXTURE) && existsSync(TOKENIZER);

test("tokenizer matches Hugging Face tokenizers", { skip: !ready && "run `make fixtures` first" }, () => {
  const tokenizer = new Tokenizer(JSON.parse(readFileSync(TOKENIZER, "utf8")));
  const { tokenizer: cases } = JSON.parse(readFileSync(FIXTURE, "utf8"));
  for (const c of cases) {
    assert.deepEqual(tokenizer.encode(c.text), c.ids, `encode ${JSON.stringify(c.text)}`);
    assert.deepEqual(tokenizer.encode(c.text, { addedTokens: "nonSpecial" }), c.split, `split ${JSON.stringify(c.text)}`);
    assert.deepEqual(tokenizer.encode(c.text, { addedTokens: false }), c.plain, `plain ${JSON.stringify(c.text)}`);
    assert.equal(tokenizer.decode(c.ids), c.text, `decode ${JSON.stringify(c.text)}`);
  }
});

test("pyJsonDumps matches Python json.dumps(ensure_ascii=False)", { skip: !existsSync(FIXTURE) && "run `make fixtures` first" }, () => {
  const { dumps } = JSON.parse(readFileSync(FIXTURE, "utf8"));
  for (const d of dumps) assert.equal(pyJsonDumps(d.value), d.text);
});

test("pyJsonDumps rejects non-finite numbers", () => {
  assert.throws(() => pyJsonDumps({ x: NaN }));
  assert.throws(() => pyJsonDumps([Infinity]));
});
